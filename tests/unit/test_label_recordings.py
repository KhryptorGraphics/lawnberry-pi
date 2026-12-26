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


def test_a_cord_that_is_not_there_is_never_guessed(tmp_path):
    """Forgotten, grown over, or not to be told from the grass: the picture teaches nothing."""
    rec = a_round(tmp_path, CORD, ENDS)
    for metres in (2.2, 3.0, 4.0, 5.0, 6.0):
        frame = frame_before(rec, metres)
        picture, _ = cord_picture(rec, frame)
        assert lr.label_round(rec, frame, picture, rows(), SURE).why_not == (
            "the wire cannot be made out"
        )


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
    # Nobody else is there, so a weak box is a mistake of the model and not somebody to leave open.
    weak = lr.label_round(rec, frame, EMPTY, rows(subject, ("person", neighbour, 0.2)), SURE)
    assert [box.how for box in weak.boxes] == ["placed"]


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
    labels = lr.label_round(rec, rec.frames[5], EMPTY, rows(("person", [0, 0, 90, 90], 0.2)), SURE)
    assert labels.why_not is None and labels.boxes == [] and labels.top > 0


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
            cv2.imwrite(str(frame.file), np.full((H, W, 3), (0, told, 0), np.uint8))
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
    for split, whose in (("train", names[:4]), ("val", names[4:])):
        pictures = sorted((out / "images" / split).glob("*.jpg"))
        assert {p.name.split("_")[0] for p in pictures} == set(whose)
        assert len(pictures) == manifest["pictures"][split] >= 5
        for picture in pictures:
            (line,) = (out / "labels" / split / f"{picture.stem}.txt").read_text().splitlines()
            cls, x, y, wide, high = map(float, line.split())
            height = cv2.imread(str(picture)).shape[0]
            assert NAMES[int(cls)] == "toy" and high * height == pytest.approx(200, abs=1.5)
            assert (x, wide * W) == (pytest.approx(0.5, abs=0.03), pytest.approx(120, abs=1.5))
    assert "test: a round of the approach tests, passed over" in capsys.readouterr().out

    assert lr.main(argv) == 2  # a finished data set is not written over
    (out / "manifest.json").unlink()
    before = Model.looked
    assert lr.main(argv) == 0 and Model.looked == before  # nothing is looked at twice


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
