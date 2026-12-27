"""``workshop/label_recordings.py``: boxes from what is known about a recording, or no picture.

The pictures are drawn, the lawns are noise and the two models are stand-ins: what is tested are the
rules. How often they are right on photos is in the modules' texts.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from _yard_rounds import SETUP, ground_seen, lawn, position, with_cord, write_recording

from backend.src.drivers.ai.yolo26 import DetectorSpec, looks
from scripts import approach_passes as ap
from workshop import label_recordings as lr
from workshop import labellers
from workshop.classes import NAMES
from workshop.detector_eval import iou

cv2 = pytest.importorskip("cv2")

W, H = 1280, 960
SURE = {model: {NAMES.index("person"): {0.8: 0.3, 0.5: 0.1}} for model in ("owlv2", "llmdet")}
SURE["owlv2"][NAMES.index("ball")] = SURE["llmdet"][NAMES.index("ball")] = {0.95: 0.6, 0.9: 0.4}


def rows(*boxes, models=("owlv2", "llmdet")):
    """What the models report: (class, box, score)."""
    found = [[*box, score, NAMES.index(name)] for name, box, score in boxes]
    return {model: found if model in models else [] for model in ("owlv2", "llmdet")}


def a_round(tmp_path, placed, spots, legs=((0, 0), (0, 21)), name="lesson"):
    root = write_recording(tmp_path, name, list(legs), placed, spots, training=True)
    return ap.read_recording(root, lr.Counter())


def frame_before(rec, metres, spot=(0, 20)):
    """The picture taken with the camera so far from the spot."""
    return min(rec.frames, key=lambda f: abs(math.dist(f.camera, spot) - metres))


def foot(metres, aside_m=0.0):
    """The pixel of a point on the ground, by a ray of its own."""
    right, ahead = ground_seen(SETUP["camera_height_m"], SETUP["camera_tilt_deg"])
    off = np.hypot(right - aside_m, ahead - metres)
    y, x = np.unravel_index(off.argmin(), off.shape)
    return float(x), float(y)


def standing(metres, wide=120, high=200, aside_m=0.0):
    """The box of something that stands there."""
    x, y = foot(metres, aside_m)
    return [x - wide / 2, y - high, x + wide / 2, y]


EMPTY = np.zeros((H, W, 3), np.uint8)
CORD = {"B1-B2": "wire"}
ENDS = {"B1": (-6, 20), "B2": (7, 21)}


def cord_picture(rec, frame, tilt=1.2, yaw=-1.5, **how):
    """What the camera sees when the cart nods by ``tilt`` and points ``yaw`` degrees off."""
    ends = [frame.seen_from_here(end) for end in rec.places["B1-B2"]]
    setup = rec.setup
    ground = ground_seen(setup.camera_height_m, setup.camera_tilt_deg + tilt, yaw)
    picture = lawn(np.random.default_rng(int(frame.at) % 97))
    picture, mask = with_cord(picture, ground, ends, **how) if how else (picture, None)
    return np.clip(picture, 0, 255).astype(np.uint8), mask


@pytest.mark.parametrize("metres", [2.2, 3.5, 5.0])
@pytest.mark.parametrize("colour", [(20, 110, 235), (190, 100, 40)])  # orange, blue
def test_a_cord_is_followed_where_it_lies_not_where_it_was_computed(tmp_path, metres, colour):
    rec = a_round(tmp_path, CORD, ENDS)
    frame = frame_before(rec, metres)
    picture, mask = cord_picture(rec, frame, colour=colour)
    labels = lr.label_round(rec, frame, picture, rows(), SURE)
    assert labels.why_not is None
    (box,) = labels.boxes
    y, x = np.nonzero(mask)
    truth = [x.min(), y.min() - labels.top, x.max(), y.max() - labels.top]
    assert NAMES[box.cls] == "wire" and box.how == "cord" and iou(box.xyxy, truth) > 0.6


def test_the_models_may_see_a_piece_of_the_cord_or_call_it_a_rope(tmp_path):
    """Close by they do see it. These are the best pictures there are, not doubtful ones."""
    rec = a_round(tmp_path, CORD, ENDS)
    frame = frame_before(rec, 3.0)
    picture, mask = cord_picture(rec, frame, colour=(20, 110, 235))
    y, x = np.nonzero(mask[:, 500:700])
    piece = [500, y.min() - 8, 700, y.max() + 8]
    for name in ("wire", "rope"):
        labels = lr.label_round(rec, frame, picture, rows((name, piece, 0.5)), SURE)
        assert labels.why_not is None and [box.how for box in labels.boxes] == ["cord"]
    # Another one somewhere else is not the cord, and a toy that lies on it is not either.
    for name, box in (("rope", [200, 700, 500, 800]), ("toy", piece)):
        labels = lr.label_round(rec, frame, picture, rows((name, box, 0.5)), SURE)
        assert labels.why_not == f"perhaps a {name}, no model is sure"


def test_a_cord_that_is_not_there_is_never_guessed(tmp_path):
    """Forgotten, grown over, or not to be told from the grass: the picture teaches nothing."""
    rec = a_round(tmp_path, CORD, ENDS)
    for metres in (2.2, 3.0, 4.0, 5.0, 6.0):
        frame = frame_before(rec, metres)
        picture, _ = cord_picture(rec, frame)
        assert lr.label_round(rec, frame, picture, rows(), SURE).why_not == (
            "the wire cannot be made out"
        )


@pytest.mark.parametrize("wide", [0.025, 0.07])
def test_the_shadow_of_a_pole_is_not_the_cord(tmp_path, wide):
    """Walking along a cord with the sun behind, the shadow of the camera's own mast lies on it."""
    rec = a_round(tmp_path, CORD, ENDS)
    for metres in (2.2, 3.0, 4.0, 5.0):
        frame = frame_before(rec, metres)
        picture, _ = cord_picture(rec, frame, colour=None, thick_m=wide)
        assert lr.label_round(rec, frame, picture, rows(), SURE).why_not == (
            "the wire cannot be made out"
        )


def test_of_two_lines_side_by_side_none_is_the_cord(tmp_path):
    """A yellow hose that somebody left 20 cm beside the orange cord: which is which?"""
    rec = a_round(tmp_path, CORD, ENDS)
    frame = frame_before(rec, 3.5)
    picture, _ = cord_picture(rec, frame, colour=(20, 110, 235))
    assert lr.label_round(rec, frame, picture, rows(), SURE).why_not is None
    ground = ground_seen(SETUP["camera_height_m"], SETUP["camera_tilt_deg"] + 1.2, -1.5)
    beside = [frame.seen_from_here((x, y + 0.2)) for x, y in rec.places["B1-B2"]]
    picture, _ = with_cord(picture.astype(np.float32), ground, beside, (40, 200, 235), 0.02)
    both = np.clip(picture, 0, 255).astype(np.uint8)
    assert lr.label_round(rec, frame, both, rows(), SURE).why_not == "the wire cannot be made out"


def test_the_edge_of_a_path_is_not_the_cord(tmp_path):
    """Along an edge, too, the colours differ all the way; but only on one side."""
    rec = a_round(tmp_path, CORD, ENDS)
    frame = frame_before(rec, 3.5)
    picture, _ = cord_picture(rec, frame)
    (x0, y0), (x1, y1) = (frame.seen_from_here(end) for end in rec.places["B1-B2"])
    right, ahead = ground_seen(SETUP["camera_height_m"], SETUP["camera_tilt_deg"])
    beyond = (right - x0) * (y1 - y0) - (ahead - y0) * (x1 - x0) < 0
    picture[beyond] = np.clip(picture[beyond].astype(int) + (70, 45, 70), 0, 255)  # gravel
    assert lr.label_round(rec, frame, picture, rows(), SURE).why_not


def test_only_a_box_that_stands_on_the_spot_is_the_thing(tmp_path):
    rec = a_round(tmp_path, {"A": "toy"}, {"A": (0, 20)})
    frame = frame_before(rec, 4.0)
    there, behind = standing(4.0, 90, 60), standing(7.5, 90, 60)
    labels = lr.label_round(rec, frame, EMPTY, rows(("toy", there, 0.2)), SURE)
    (box,) = labels.boxes
    assert box.how == "placed" and box.xyxy[3] == pytest.approx(there[3] - labels.top, abs=1)

    apart = [there[0] + 45, there[1], there[2] + 45, there[3]]
    for wrong in (
        rows(("toy", behind, 0.9)),  # the same direction, but farther away
        rows(("ball", there, 0.9)),
        rows(("toy", there, 0.9), models=("owlv2",)),
        {**rows(("toy", there, 0.9)), "llmdet": rows(("toy", apart, 0.9))["llmdet"]},
    ):
        assert "do not agree on the toy" in lr.label_round(rec, frame, EMPTY, wrong, SURE).why_not


def test_somebody_who_is_not_written_down_spoils_the_picture(tmp_path):
    rec = a_round(tmp_path, {"A": "person"}, {"A": (0, 20)})
    frame = frame_before(rec, 5.0)
    subject = ("person", standing(5.0, 90, 330), 0.9)
    neighbour = standing(7.0, 60, 250, aside_m=4.5)
    alone = lr.label_round(rec, frame, EMPTY, rows(subject), SURE)
    assert [box.how for box in alone.boxes] == ["placed"]
    two = lr.label_round(rec, frame, EMPTY, rows(subject, ("person", neighbour, 0.35)), SURE)
    assert two.why_not == "a person that is not written down"
    # Both models see somebody, neither is sure. Only one of them does: that is a mistake.
    weak = rows(subject, ("person", neighbour, 0.2))
    assert lr.label_round(rec, frame, EMPTY, weak, SURE).why_not == (
        "perhaps a person, no model is sure"
    )
    weak["llmdet"].pop()
    alone = lr.label_round(rec, frame, EMPTY, weak, SURE)
    assert [box.how for box in alone.boxes] == ["placed"]


def test_a_cart_that_is_pulled_back_sees_the_thing_it_goes_away_from(tmp_path):
    """The way it goes tells where the camera looks, but not then. In these pictures the toy is 2.5
    to 8 m in front; taken for lawn with nothing on it they would teach that a toy is nothing."""
    legs = [(0, 0), (0, 17.5), (0, 12)]
    for placed, spots in (({"A": "toy"}, {"A": (0, 20)}), (CORD, ENDS)):
        rec = a_round(tmp_path, placed, spots, legs=legs, name=f"back{len(spots)}")
        back = [frame for frame in rec.frames if frame.way[1] < -0.9]
        assert len(back) > 40
        for frame in back[::5]:
            assert lr.label_round(rec, frame, EMPTY, rows(), SURE).why_not


@pytest.mark.parametrize(
    ("spot", "metres", "why"),
    [
        ((2.4, 20), 2.25, "half in the picture"),  # 47 degrees to the side: in the lower corner
        ((2.9, 20), 2.35, "half in the picture"),  # 51 degrees: just outside, when the cart nods
        ((3.4, 20), 2.35, "half in the picture"),  # 55 degrees: a bicycle's wheel still shows
        ((6.0, 20), 6.55, "do not agree"),  # 42 degrees, 8.9 m away: above the lawn's end, but nods
    ],
)
def test_a_thing_at_the_side_of_the_picture_is_not_forgotten(tmp_path, spot, metres, why):
    rec = a_round(tmp_path, {"A": "toy"}, {"A": spot}, name="side")
    frame = min(rec.frames, key=lambda f: abs(20 - f.camera[1] - metres))
    assert why in lr.label_round(rec, frame, EMPTY, rows(), SURE).why_not
    # Two metres more to the side it is out of the picture for good: the lawn is empty.
    rec = a_round(tmp_path, {"A": "toy"}, {"A": (spot[0] + 6, 20)}, name="out")
    frame = min(rec.frames, key=lambda f: abs(20 - f.camera[1] - metres))
    empty = lr.label_round(rec, frame, EMPTY, rows(), SURE)
    assert empty.why_not is None and empty.boxes == []


def test_a_thing_behind_the_lawn_counts_when_somebody_tall_lifts_the_cut(tmp_path):
    placed = {"A": "person", "C": "toy"}
    rec = a_round(tmp_path, placed, {"A": (0, 20), "C": (1.5, 28)}, name="far")
    frame = frame_before(rec, 4.5)
    person = ("person", standing(4.5, 100, 400), 0.9)
    assert (
        "do not agree on the toy" in lr.label_round(rec, frame, EMPTY, rows(person), SURE).why_not
    )
    toy = ("toy", standing(12.5, 40, 25, aside_m=1.5), 0.4)
    both = lr.label_round(rec, frame, EMPTY, rows(person, toy), SURE)
    assert [NAMES[box.cls] for box in both.boxes] == ["person", "toy"]
    # What nobody wrote down is seen there as well: the neighbour's fence.
    fence = ("fence", [700, 150, 1200, 260], 0.4)
    assert lr.label_round(rec, frame, EMPTY, rows(person, toy, fence), SURE).why_not == (
        "perhaps a fence, no model is sure"
    )
    # Without the person the lawn ends in front of both, and the picture is a picture of the lawn.
    rec = a_round(tmp_path, {"C": "toy"}, {"C": (1.5, 32.5)}, name="cut")
    lawn_only = lr.label_round(rec, frame_before(rec, 4.5), EMPTY, rows(fence), SURE)
    assert lawn_only.why_not is None and lawn_only.boxes == []


def test_a_part_of_the_thing_is_not_another_thing(tmp_path):
    rec = a_round(tmp_path, {"A": "bicycle"}, {"A": (0, 20)})
    frame = frame_before(rec, 4.0)
    whole = standing(4.0, 260, 180)
    wheel = [whole[0], whole[3] - 100, whole[0] + 100, whole[3]]
    found = rows(("bicycle", whole, 0.5), ("bicycle", wheel, 0.4))
    assert len(lr.label_round(rec, frame, EMPTY, found, SURE).boxes) == 1
    beside = [whole[2] + 20, whole[1], whole[2] + 280, whole[3]]
    found = rows(("bicycle", whole, 0.5), ("bicycle", beside, 0.4))
    assert lr.label_round(rec, frame, EMPTY, found, SURE).why_not == (
        "perhaps a bicycle, no model is sure"
    )


def test_two_things_never_share_a_box(tmp_path):
    """Two balls one behind the other, and the models draw only one of them."""
    rec = a_round(tmp_path, {"A": "ball", "C": "ball"}, {"A": (0, 20), "C": (0.2, 20.1)})
    frame = frame_before(rec, 5.5)
    one = ("ball", standing(5.5, 60, 60, aside_m=0.1), 0.5)
    assert lr.label_round(rec, frame, EMPTY, rows(one), SURE).why_not == (
        "the ball and the ball cannot be told apart"
    )


def test_what_stands_behind_the_lawn_is_cut_off_but_never_the_subject(tmp_path):
    """Nobody wrote down the shed at the fence: left in, it would teach that a shed is nothing."""
    rec = a_round(tmp_path, {"A": "toy"}, {"A": (0, 20)})
    frame = frame_before(rec, 4.0)
    low = lr.label_round(rec, frame, EMPTY, rows(("toy", standing(4.0, 90, 60), 0.5)), SURE)
    assert foot(9.2)[1] < low.top < foot(8.2)[1]
    # The sure ball at the far end is gone with the rest; the near one stays, moved with the cut.
    far, near = [600, 100, 640, 140], [100, 700, 160, 760]
    found = rows(("toy", standing(4.0, 90, 60), 0.5), ("ball", far, 0.9), ("ball", near, 0.9))
    balls = [b for b in lr.label_round(rec, frame, EMPTY, found, SURE).boxes if b.how == "0.95"]
    assert [b.xyxy for b in balls] == [(100, 700 - low.top, 160, 760 - low.top)]

    rec = a_round(tmp_path, {"A": "person"}, {"A": (0, 20)}, name="tall")
    high = standing(5.0, 100, 330)
    tall = lr.label_round(rec, frame_before(rec, 5.0), EMPTY, rows(("person", high, 0.9)), SURE)
    (box,) = tall.boxes
    assert 0 < tall.top < high[1] and box.xyxy[3] - box.xyxy[1] == pytest.approx(330)


def test_an_empty_lawn_is_kept_as_empty(tmp_path):
    rec = a_round(tmp_path, {}, {})
    far, near = [0, 0, 90, 90], [600, 500, 700, 800]
    labels = lr.label_round(rec, rec.frames[5], EMPTY, rows(("person", far, 0.2)), SURE)
    assert labels.why_not is None and labels.boxes == [] and labels.top > 0
    # Both models see somebody on it, neither is sure.
    labels = lr.label_round(rec, rec.frames[5], EMPTY, rows(("person", near, 0.2)), SURE)
    assert labels.why_not == "perhaps a person, no model is sure"


def test_a_box_twice_the_usual_size_is_not_the_thing(tmp_path):
    rec = a_round(tmp_path, {"A": "toy"}, {"A": (0, 20)})

    def seen(wide):
        labels = []
        for frame in lr.differing([f for f in rec.frames if 2 < 20 - f.camera[1] < 6]):
            box = standing(20 - frame.camera[1], wide, 60)
            labels.append(lr.label_round(rec, frame, EMPTY, rows(("toy", box, 0.5)), SURE))
        return labels

    labels = seen(60)
    assert len(labels) >= lr.SIZES_NEEDED and not any(label.why_not for label in labels)
    labels[3].sizes["A"] = tuple(2.5 * size for size in labels[3].sizes["A"])
    lr.drop_odd_sizes(rec, labels)
    assert [n for n, label in enumerate(labels) if label.why_not] == [3]


def test_the_middle_is_the_part_the_detector_looks_at_twice():
    spec = DetectorSpec("yolo26", lr.LOOK_PX, ("person",), 0.25, 100, "t", middle_look=True)
    for size in ((W, H), (1280, 720), (1920, 1080), (800, 600)):
        _, (_, middle) = looks(np.zeros((*size[::-1], 3), np.uint8), spec)
        (x0, y0, x1, y1), boxes = lr.second_look(lr.Labels(), *size)
        assert boxes == []
        assert (x0, y0) == (middle.left, middle.top)
        assert (x1 - x0, y1 - y0) == (middle.src_w, middle.src_h)
    assert lr.second_look(lr.Labels(), 640, 480) is None  # nothing there that is not in the whole


def test_the_box_of_a_cord_in_the_middle_is_round_the_part_of_it_there(tmp_path):
    """Across the lawn at a slant: the box of all of it, cut to the middle, would be too high."""
    rec = a_round(tmp_path, CORD, {"B1": (-5, 17), "B2": (6, 23)})
    frame = frame_before(rec, 4.0)
    picture, mask = cord_picture(rec, frame, colour=(20, 110, 235))
    labels = lr.label_round(rec, frame, picture, rows(), SURE)
    (x0, y0, x1, y1), (box,) = lr.second_look(labels, W, H)
    assert y0 == max(0, 160 - labels.top) and (x0, x1, y1) == (320, 960, 800 - labels.top)
    seen_y, seen_x = np.nonzero(mask[y0 + labels.top : y1 + labels.top, x0:x1])
    true = [seen_x.min(), seen_y.min(), seen_x.max(), seen_y.max()]
    assert box.how == "cord" and iou(box.xyxy, true) > 0.85
    whole = labels.boxes[0].xyxy
    assert whole[3] - whole[1] > 1.5 * (box.xyxy[3] - box.xyxy[1])


@pytest.mark.parametrize(
    ("box", "kept"),
    [
        ([500, 300, 600, 400], [180, 140, 280, 240]),  # all of it
        ([290, 300, 390, 400], [0, 140, 70, 240]),  # most of it
        ([235, 300, 335, 400], None),  # an arm: too little for a box, too much for none
        ([100, 300, 200, 400], []),  # beside it
    ],
)
def test_a_bit_of_a_thing_at_the_edge_of_the_middle_spoils_it(box, kept):
    look = lr.second_look(lr.Labels([lr.Box(0, tuple(box), "0.9")]), W, H)
    if kept is None:
        assert look is None
    else:
        assert [list(b.xyxy) for b in look[1]] == ([kept] if kept else [])


def test_a_bit_of_a_cord_at_the_edge_of_the_middle_spoils_it():
    def across(first, last):
        path = np.stack([np.arange(first, last), np.full(last - first, 500.0)], 1)
        return lr.second_look(lr.Labels([lr.Box(27, (first, 490, last, 510), "cord", path)]), W, H)

    assert across(0, 360) is None  # 40 pixels of it
    assert across(0, 320)[1] == []
    (box,) = across(0, 500)[1]
    assert box.xyxy == pytest.approx((0, 333.6, 182, 346.4), abs=1.5)


def test_a_free_drive_is_labelled_only_where_the_scores_allow_it():
    here, there = [100, 100, 200, 400], [700, 100, 800, 400]
    sure = lr.label_drive(rows(("person", here, 0.35)), SURE)
    assert [(NAMES[b.cls], b.how) for b in sure.boxes] == [("person", "0.8")]
    assert lr.label_drive(rows(("person", here, 0.9), ("person", there, 0.15)), SURE).why_not == (
        "perhaps a person, no model is sure"
    )
    assert lr.label_drive(rows(("person", here, 0.05)), SURE).boxes == []
    # A ball needs one model at 95 of 100, or both at 90 about the same box.
    assert lr.label_drive(rows(("ball", here, 0.65), models=("owlv2",)), SURE).boxes
    assert not lr.label_drive(rows(("ball", here, 0.45), models=("owlv2",)), SURE).boxes
    assert len(lr.label_drive(rows(("ball", here, 0.45)), SURE).boxes) == 1
    # Classes nobody has measured, a cord above all: what both see must not pass for grass.
    for name in ("wire", "child", "hose"):
        both = rows((name, here, 0.95))
        assert lr.label_drive(both, SURE).why_not == f"perhaps a {name}, no model is sure"
        assert lr.label_drive({**both, "owlv2": []}, SURE).boxes == []
    # One thing under two names keeps the one that is right more often.
    both = lr.label_drive(rows(("ball", here, 0.65), ("person", here, 0.35)), SURE)
    assert [NAMES[b.cls] for b in both.boxes] == ["ball"]


class Model:
    """Sees a toy where it stands in the pictures of the lesson, and nothing anywhere else."""

    looked = 0

    def __init__(self, device):
        assert device == "cpu"

    def look(self, picture):
        Model.looked += 1
        _, green, _ = picture.getpixel((5, 5))
        return [[*standing(green / 20), 0.5, NAMES.index("toy")]] if green else []


def test_the_whole_way_from_recordings_to_a_data_set(tmp_path, monkeypatch, capsys):
    pytest.importorskip("PIL")
    yard, out = tmp_path / "yard", tmp_path / "set"
    names = ["r1", "r2", "r3", "r4", "r5"]
    whole = {"train": ["r2", "r3", "r4", "r5"], "val": ["r1"]}  # by their names, for good
    for name in [*names, "test"]:
        placed, spots = {"A": "toy"}, {"A": (0, 20)}
        training = name != "test"
        root = write_recording(
            yard, name, [(0, 14), (0, 18)], placed, spots, training=training, speed=1.0
        )
        rec = ap.read_recording(root, lr.Counter())
        for frame in rec.frames:
            told = round(20 * math.dist(frame.camera, rec.places["A"][0]))  # as a colour
            if frame.file.name == "000004.jpg":
                told = 0  # one picture in which the models find nothing
            picture = np.full((H, W, 3), (0, told, 0), np.uint8)
            if frame.file.name != "000006.jpg":  # one through a lens that sees nothing
                picture[:, W // 2 :, 2] = 255
            cv2.imwrite(str(frame.file), picture)
        for file in (yard / name / ap.CAMERA).glob("*.jpg"):
            file.rename(file.with_name(f"{name}_{file.name}"))
        index = root / "frames.jsonl"
        index.write_text(index.read_text().replace(f"{ap.CAMERA}/", f"{ap.CAMERA}/{name}_"))
    monkeypatch.setattr(lr, "LABELLERS", {"owlv2": Model, "llmdet": Model})
    argv = ["--recordings", str(yard), "--out", str(out), "--device", "cpu"]
    assert lr.main(argv) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert sorted(manifest["recordings"]) == names
    assert manifest["left_out"]["the models do not agree on the toy"] == 5
    assert manifest["left_out"]["nothing to see in the picture"] == 5
    looked_at = 0
    for split, whose in whole.items():
        pictures = sorted((out / "images" / split).glob("*.jpg"))
        middles = [p for p in pictures if p.stem.endswith("_middle")]
        assert {p.name.split("_")[0] for p in pictures} == set(whose)
        assert len(pictures) == 2 * len(middles) == 2 * manifest["pictures"][split] >= 10
        looked_at += len(pictures)
        for picture in pictures:
            (line,) = (out / "labels" / split / f"{picture.stem}.txt").read_text().splitlines()
            cls, x, y, wide, high = map(float, line.split())
            height, width = cv2.imread(str(picture)).shape[:2]
            assert NAMES[int(cls)] == "toy" and x == pytest.approx(0.5, abs=0.06)
            # As large in the middle, which is half as wide: twice the size for the detector.
            assert width == (640 if picture in middles else W)
            assert wide * width == pytest.approx(120, abs=1.5)
            assert high * height == pytest.approx(200, abs=12 if picture in middles else 1.5)
    assert manifest["looks"] == looked_at
    assert "test: a round of the approach tests, passed over" in capsys.readouterr().out

    assert lr.main(argv) == 2  # a finished data set is not written over
    # Cut off while it wrote, and one recording fewer now: nothing of the old run stays behind.
    (out / "manifest.json").unlink()
    (yard / "r2" / "frames.jsonl").rename(yard / "r2" / "gone")
    before = Model.looked
    assert lr.main(argv) == 0 and Model.looked == before  # nothing is looked at twice
    kept = {p.name.split("_")[0] for p in out.glob("images/*/*.jpg")}
    assert kept == {"r1", "r3", "r4", "r5"}
    rows_ = [json.loads(line)["image"] for line in (out / "samples.jsonl").open()]
    assert sorted(rows_) == sorted(str(p.relative_to(out)) for p in out.glob("images/*/*.jpg"))

    # A folder of something else is not touched, and half a recording is not labelled.
    other = tmp_path / "photos"
    (other / "images" / "train").mkdir(parents=True)
    (other / "images" / "train" / "a.jpg").write_bytes(b"x")
    argv[3] = str(other)
    assert lr.main(argv) == 2 and (other / "images" / "train" / "a.jpg").exists()
    for picture in (yard / "r3" / ap.CAMERA).glob("*.jpg"):
        picture.unlink()
    argv[3] = str(tmp_path / "another")
    capsys.readouterr()
    assert lr.main(argv) == 2 and "pictures are missing" in capsys.readouterr().err


def test_the_scores_hold_only_for_the_phrases_they_were_measured_with(monkeypatch):
    sure = labellers.sure_scores()
    person = NAMES.index("person")
    assert sure["owlv2"][person][0.95] > sure["owlv2"][person][0.5] >= labellers.MIN_SCORE["owlv2"]
    monkeypatch.setitem(labellers.ADDED, "toy", ["plush toy"])
    with pytest.raises(SystemExit, match="the phrases have changed"):
        labellers.sure_scores()


def test_owlv2_sees_the_square_filled_with_black():
    """transformers 4 fills it with grey; the scores were measured with black."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    image = pytest.importorskip("PIL.Image")
    pixels = labellers.owl_pixels(image.new("RGB", (1280, 960), "white"), torch.device("cpu"))
    assert pixels.shape == (1, 3, labellers.OWL_SIDE, labellers.OWL_SIDE)
    red = pixels[0, 0] * labellers.CLIP_SPREAD[0] + labellers.CLIP_MEAN[0]
    assert red[:740].min() == pytest.approx(1, abs=1e-4)
    assert red[775:].max() == pytest.approx(0, abs=1e-4)


def test_position_helper_is_the_one_the_tool_reads():
    """The simulated yard and the tool agree on where east is."""
    at = position(3, 4)
    assert ap.metres(at["latitude"], at["longitude"], (38.0, -91.0)) == pytest.approx((3, 4))
