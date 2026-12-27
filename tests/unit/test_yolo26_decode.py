"""YOLO26 head decoding: geometry, letterbox inversion, top-k and spec loading."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest

from backend.src.drivers.ai.yolo26 import (
    SPEC_SCHEMA,
    SPEC_SCHEMA_CLASS_CONF,
    SPEC_SCHEMA_MIDDLE_LOOK,
    SPEC_SCHEMA_OFFSET,
    DetectorSpec,
    Letterbox,
    decode_looks,
    decode_yolo26,
    join_looks,
    letterbox_params,
    load_detector_spec,
    looks,
    spec_path_for,
)

NAMES = tuple(f"c{i}" for i in range(6))
NEG = -20.0  # sigmoid ≈ 2e-9: below any threshold


def _spec(**kw) -> DetectorSpec:
    base = dict(
        arch="yolo26", input_size=640, class_names=NAMES, conf_threshold=0.25, max_det=100, tag="t"
    )
    base.update(kw)
    return DetectorSpec(**base)


def _outputs(nc: int = len(NAMES)) -> dict[str, np.ndarray]:
    out = {}
    for i, g in enumerate((80, 40, 20)):
        out[f"box{i}"] = np.zeros((1, g, g, 4), np.float32)
        out[f"cls{i}"] = np.full((1, g, g, nc), NEG, np.float32)
    return out


IDENTITY = letterbox_params(640, 640, 640)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def test_single_anchor_geometry():
    out = _outputs()
    out["box0"][0, 20, 10] = 2.0
    out["cls0"][0, 20, 10, 3] = 4.0

    dets = decode_yolo26(out, _spec(), IDENTITY)

    assert len(dets) == 1
    det = dets[0]
    assert det["class"] == NAMES[3]
    assert det["class_id"] == 3
    assert det["confidence"] == pytest.approx(_sigmoid(4.0))
    assert det["bbox"] == pytest.approx([68, 148, 100, 180], abs=1e-4)


def test_letterbox_mapping_1280x720():
    lb = letterbox_params(1280, 720, 640)
    assert lb.scale == 0.5
    assert lb.pad_x == 0
    assert lb.pad_y == 140

    # stride-32 cell (x=4, y=8): centre (144, 272); distances give (100,240)-(200,340).
    out = _outputs()
    out["box2"][0, 8, 4] = [44 / 32, 32 / 32, 56 / 32, 68 / 32]
    out["cls2"][0, 8, 4, 0] = 3.0

    dets = decode_yolo26(out, _spec(), lb)

    assert len(dets) == 1
    assert dets[0]["bbox"] == pytest.approx([200, 200, 400, 400], abs=1e-4)


def test_threshold_boundary_is_inclusive():
    out = _outputs()
    out["box1"][0, 5, 5] = 1.0
    out["cls1"][0, 5, 5, 1] = 0.0  # sigmoid 0.5

    assert len(decode_yolo26(out, _spec(conf_threshold=0.5), IDENTITY)) == 1
    assert len(decode_yolo26(out, _spec(conf_threshold=0.25), IDENTITY)) == 1
    assert decode_yolo26(out, _spec(conf_threshold=0.6), IDENTITY) == []


def test_the_logit_offset_raises_every_confidence_and_nothing_else():
    out = _outputs()
    out["box1"][0, 5, 5] = 1.0
    out["cls1"][0, 5, 5, 1] = -1.5  # 0.18 as the chip says it, under the threshold
    out["box2"][0, 8, 4] = 2.0
    out["cls2"][0, 8, 4, 0] = 2.0

    [plain] = decode_yolo26(out, _spec(), IDENTITY)
    strong, weak = decode_yolo26(out, _spec(logit_offset=1.0), IDENTITY)

    assert (strong["class_id"], strong["bbox"]) == (plain["class_id"], plain["bbox"])
    assert plain["confidence"] == pytest.approx(_sigmoid(2.0))
    assert strong["confidence"] == pytest.approx(_sigmoid(3.0))
    assert weak["class_id"] == 1 and weak["confidence"] == pytest.approx(_sigmoid(-0.5))


@pytest.mark.parametrize(
    ("single", "limits", "kept"),
    [
        (0.25, {}, True),
        (0.25, {NAMES[3]: 0.25}, True),
        (0.25, {NAMES[3]: 0.5}, False),
        (0.5, {NAMES[3]: 0.25}, True),  # a class limit may be below the single one
        (0.5, {NAMES[2]: 0.25}, False),  # another class's limit changes nothing
    ],
)
def test_a_class_limit_decides_instead_of_the_single_one(single, limits, kept):
    out = _outputs()
    out["box1"][0, 5, 5] = 1.0
    out["cls1"][0, 5, 5, 3] = math.log(0.3 / 0.7)  # a box of confidence 0.3

    dets = decode_yolo26(out, _spec(conf_threshold=single, class_conf_thresholds=limits), IDENTITY)

    assert [round(d["confidence"], 6) for d in dets] == ([0.3] if kept else [])
    if kept:  # the box says which limit of its own class it passed
        assert dets[0].get("conf_limit") == limits.get(NAMES[3])


def test_two_classes_at_one_anchor():
    out = _outputs()
    out["box0"][0, 30, 30] = 1.0
    out["cls0"][0, 30, 30, 0] = 2.0
    out["cls0"][0, 30, 30, 5] = 1.0

    dets = decode_yolo26(out, _spec(), IDENTITY)

    assert [d["class_id"] for d in dets] == [0, 5]
    assert dets[0]["bbox"] == dets[1]["bbox"]


def test_max_det_caps_output():
    out = _outputs()
    for x in range(10):
        out["box0"][0, 0, x] = 1.0
        out["cls0"][0, 0, x, 2] = 1.0 + x * 0.1

    dets = decode_yolo26(out, _spec(max_det=3), IDENTITY)

    assert len(dets) == 3
    expected = [_sigmoid(1.9), _sigmoid(1.8), _sigmoid(1.7)]
    assert [d["confidence"] for d in dets] == pytest.approx(expected)


def test_wrong_tensor_count_or_class_count_raises():
    out = _outputs()
    del out["box2"]
    with pytest.raises(ValueError):
        decode_yolo26(out, _spec(), IDENTITY)

    with pytest.raises(ValueError):
        decode_yolo26(_outputs(nc=7), _spec(), IDENTITY)

    four = tuple("abcd")
    with pytest.raises(ValueError):
        decode_yolo26(_outputs(nc=4), _spec(class_names=four), IDENTITY)


def test_dict_order_does_not_matter():
    out = _outputs()
    rng = np.random.default_rng(0)
    for i in range(3):
        out[f"box{i}"] = rng.uniform(0.5, 3.0, out[f"box{i}"].shape).astype(np.float32)
        out[f"cls{i}"] = rng.normal(-3.0, 2.0, out[f"cls{i}"].shape).astype(np.float32)
    items = list(out.items())
    random.Random(1).shuffle(items)

    assert decode_yolo26(dict(items), _spec(), IDENTITY) == decode_yolo26(out, _spec(), IDENTITY)


def _write_spec(path, **overrides):
    data = {
        "schema": SPEC_SCHEMA,
        "arch": "yolo26",
        "input_size": 640,
        "class_names": list(NAMES),
        "conf_threshold": 0.3,
        "max_det": 50,
        "tag": "x",
    }
    data.update(overrides)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_spec_loading(tmp_path):
    hef = tmp_path / "yolo26s_x.hef"
    hef.write_bytes(b"")
    _write_spec(tmp_path / "yolo26s_x.json")
    link = tmp_path / "detector.hef"
    link.symlink_to("yolo26s_x.hef")

    assert spec_path_for(link) == (tmp_path / "yolo26s_x.json").resolve()
    spec = load_detector_spec(link)
    assert spec.class_names == NAMES
    assert spec.conf_threshold == 0.3
    assert spec.max_det == 50
    assert spec.tag == "x"


def test_spec_missing_or_invalid(tmp_path):
    hef = tmp_path / "m.hef"
    with pytest.raises(FileNotFoundError):
        load_detector_spec(hef)

    _write_spec(tmp_path / "m.json", schema="other/1")
    with pytest.raises(ValueError):
        load_detector_spec(hef)

    _write_spec(tmp_path / "m.json", conf_threshold=1.0)
    with pytest.raises(ValueError):
        load_detector_spec(hef)


def test_the_logit_offset_is_optional_and_checked(tmp_path):
    hef = tmp_path / "m.hef"
    for none in ({}, {"logit_offset": 0}, {"logit_offset": 0, "schema": SPEC_SCHEMA_OFFSET}):
        _write_spec(tmp_path / "m.json", **none)
        assert load_detector_spec(hef).logit_offset == 0.0
    _write_spec(tmp_path / "m.json", schema=SPEC_SCHEMA_OFFSET, logit_offset=-1)
    assert load_detector_spec(hef).logit_offset == -1.0

    for bad in (True, "0.9", None, [0.9], float("nan"), float("inf"), 3.1, -3.1):
        _write_spec(tmp_path / "m.json", schema=SPEC_SCHEMA_OFFSET, logit_offset=bad)
        with pytest.raises(ValueError, match="logit_offset"):
            load_detector_spec(hef)


def test_an_offset_is_only_read_from_a_sidecar_that_older_decoders_refuse(tmp_path):
    # The decoder on the Pi in December 2026 compared the schema with "lawnberry-detector/1" and
    # ignored keys it did not know: under /1 the model would run there without its correction.
    assert SPEC_SCHEMA_OFFSET != SPEC_SCHEMA == "lawnberry-detector/1"
    hef = tmp_path / "m.hef"

    _write_spec(tmp_path / "m.json", logit_offset=1.07)
    with pytest.raises(ValueError, match="needs schema 'lawnberry-detector/2'"):
        load_detector_spec(hef)

    _write_spec(tmp_path / "m.json", schema=SPEC_SCHEMA_OFFSET)  # the offset itself was forgotten
    with pytest.raises(ValueError, match="logit_offset must be"):
        load_detector_spec(hef)


def test_letterbox_pads_with_gray():
    pytest.importorskip("cv2")
    from backend.src.drivers.ai.yolo26 import letterbox

    img = np.zeros((720, 1280, 3), np.uint8)
    tensor, lb = letterbox(img, 640)

    assert tensor.shape == (1, 640, 640, 3)
    assert tensor.dtype == np.uint8
    assert (tensor[0, :140] == 114).all()
    assert (tensor[0, 140:500] == 0).all()
    assert (tensor[0, 500:] == 114).all()
    assert lb.pad_y == 140


# --- the second look, at the middle of the picture as it is ---------------------------------------

EYE = letterbox_params(1280, 960, 640)
MIDDLE = Letterbox(1.0, 0.0, 0.0, 640, 640, left=320, top=160)


def test_the_second_look_is_the_middle_pixel_for_pixel():
    pytest.importorskip("cv2")
    picture = np.random.default_rng(0).integers(0, 255, (960, 1280, 3), np.uint8)

    tensor, lbs = looks(picture, _spec(middle_look=True))

    assert tensor.shape == (2, 640, 640, 3) and tensor.dtype == np.uint8
    np.testing.assert_array_equal(tensor[1], picture[160:800, 320:960])
    assert lbs == [EYE, MIDDLE]
    once, only = looks(picture, _spec())
    np.testing.assert_array_equal(once, tensor[:1])
    assert only == [EYE]


@pytest.mark.parametrize("size", [(640, 640), (480, 640)])  # the Thor's eyes are 640x480
def test_a_picture_no_larger_than_the_input_is_looked_at_once(size):
    tensor, lbs = looks(np.zeros((*size, 3), np.uint8), _spec(middle_look=True))
    assert len(tensor) == len(lbs) == 1


def test_a_box_of_each_look_lies_where_the_thing_is_in_the_picture():
    first, second = _outputs(), _outputs()
    first["box1"][0, 20, 20] = 1.0  # stride 16, centre (328, 328): (312, 312)-(344, 344)
    first["cls1"][0, 20, 20, 2] = 3.0
    second["box0"][0, 10, 50] = 1.0  # stride 8, centre (404, 84): (396, 76)-(412, 92)
    second["cls0"][0, 10, 50, 4] = 2.0
    both = {name: np.concatenate((first[name], second[name])) for name in first}

    large, small = decode_looks(both, _spec(), [EYE, MIDDLE])

    # The whole picture is at half its size, 80 rows down; the middle begins at (320, 160).
    assert (large["class_id"], large["bbox"]) == (2, pytest.approx([624, 464, 688, 528]))
    assert (small["class_id"], small["bbox"]) == (4, pytest.approx([716, 236, 732, 252]))


def _seen(box, confidence=0.6, class_id=0):
    return {"class": NAMES[class_id], "class_id": class_id, "confidence": confidence, "bbox": box}


@pytest.mark.parametrize("whole, middle", [(0.7, 0.4), (0.3, 0.8)])
def test_what_both_looks_saw_is_one_thing_in_a_box_around_both(whole, middle):
    blurred, sharp = [600, 400, 660, 470], [604, 398, 655, 462]
    joined = join_looks([[_seen(blurred, whole)], [_seen(sharp, middle)]], [EYE, MIDDLE], 100)
    assert joined == [_seen([600, 398, 660, 470], max(whole, middle))]


@pytest.mark.parametrize("ends", [800, 797, 795, 760, 620])  # the lower edge of the middle: 800
def test_somebody_the_middle_cuts_off_is_not_reported_farther_away(ends):
    """The lower edge of a box says how far away its thing is. The middle ends above the feet of
    somebody who stands close, and a box that is cut off does not always end exactly there."""
    person, cut_off = _seen([520, 200, 760, 940], 0.6), _seen([522, 204, 758, ends], 0.8)
    joined = join_looks([[person], [cut_off]], [EYE, MIDDLE], 100)
    assert joined == [_seen(person["bbox"], 0.8)]


def test_what_goes_on_beyond_the_middle_is_one_thing_with_its_piece_in_there():
    fence = _seen([10, 300, 1270, 420], 0.5)
    assert join_looks([[fence], [_seen([320, 305, 960, 415], 0.6)]], [EYE, MIDDLE], 100) == [
        _seen(fence["bbox"], 0.6)
    ]
    # Seen in the middle only, a piece is better than nothing.
    piece = _seen([320, 305, 640, 415], 0.6)
    assert join_looks([[], [piece]], [EYE, MIDDLE], 100) == [piece | {"cut_off": ["left"]}]


@pytest.mark.parametrize(
    ("whole", "middle", "cut_off"),
    [
        # Only the middle, columns 320 to 960, saw it; its boxes stop a little short of its sides.
        (None, [(335, 700)], ["left"]),
        (None, [(500, 945)], ["right"]),
        (None, [(320, 960)], ["left", "right"]),
        (None, [(345, 935)], None),
        # The first look saw it end there, or go on beyond.
        ((330, 700), [(320, 690)], None),
        ((500, 965), [(500, 960)], None),
        ((10, 1270), [(320, 960)], None),
        # The first look lost it before the side; on the other side it saw the end.
        ((330, 880), [(320, 960)], ["right"]),
        # Two boxes in the middle for the one of the first look.
        ((500, 880), [(320, 880), (500, 960)], ["left", "right"]),
    ],
)
def test_a_side_of_the_middle_cuts_off_what_no_look_saw_end_there(whole, middle, cut_off):
    first = [] if whole is None else [_seen([whole[0], 300, whole[1], 420], 0.5)]
    second = [_seen([x0, 300, x1, 420]) for x0, x1 in middle]
    (one,) = join_looks([first, second], [EYE, MIDDLE], 100)
    assert one.get("cut_off") == cut_off


def test_no_look_takes_away_what_the_other_one_saw():
    # Somebody far off, at the edge of the middle, in the box of somebody who stands close.
    near, far_off = _seen([200, 40, 620, 950], 0.9), _seen([345, 420, 394, 540], 0.55)
    assert join_looks([[near], [far_off]], [EYE, MIDDLE], 100) == [near, far_off]
    # Two people whom the whole picture shows as one: the box goes round both of them.
    both = _seen([620, 300, 990, 700], 0.65)
    apart = [_seen([770, 300, 960, 700], 0.7), _seen([640, 300, 830, 700], 0.6)]
    assert join_looks([[both], apart], [EYE, MIDDLE], 100) == [_seen(both["bbox"], 0.7)]


def test_things_that_only_lie_close_together_stay_apart():
    first, second = _seen([500, 400, 560, 470]), _seen([540, 400, 600, 470], 0.5)
    other_kind = _seen([500, 400, 560, 470], 0.4, class_id=1)
    far = _seen([20, 400, 80, 470], 0.3)
    joined = join_looks([[first, far], [second, other_kind]], [EYE, MIDDLE], 100)
    assert joined == [first, second, other_kind, far]  # the most confident first
    assert join_looks([[first, far], [second, other_kind]], [EYE, MIDDLE], 2) == [first, second]


def test_two_boxes_in_the_middle_for_one_thing_become_one():
    twins = [_seen([500, 400, 600, 500], 0.8), _seen([505, 400, 605, 500], 0.7)]
    joined = join_looks([[_seen([502, 400, 602, 500], 0.5)], twins], [EYE, MIDDLE], 100)
    assert joined == [_seen([500, 400, 605, 500], 0.8)]


def test_a_thing_goes_to_the_box_it_fits_best():
    # A dog before a larger one: the middle's box overlaps both by half, one of them by more.
    large, small = _seen([500, 400, 600, 500], 0.7), _seen([500, 400, 580, 480], 0.4)
    for whole in ([large, small], [small, large]):
        joined = join_looks([whole, [_seen([500, 400, 578, 482])]], [EYE, MIDDLE], 100)
        assert joined == [large, _seen([500, 400, 580, 482], 0.6)]


def test_the_second_look_is_only_read_from_a_schema_that_older_decoders_refuse(tmp_path):
    hef = tmp_path / "m.hef"
    limits = {NAMES[1]: 0.15}
    _write_spec(
        tmp_path / "m.json",
        schema=SPEC_SCHEMA_MIDDLE_LOOK,
        middle_look=True,
        class_conf_thresholds=limits,
        logit_offset=1.07,
    )
    spec = load_detector_spec(hef)
    assert spec.middle_look and spec.class_conf_thresholds == limits and spec.logit_offset == 1.07

    _write_spec(tmp_path / "m.json")
    assert load_detector_spec(hef).middle_look is False
    for schema, extra in (
        (SPEC_SCHEMA, {}),
        (SPEC_SCHEMA_OFFSET, {"logit_offset": 0.0}),
        (SPEC_SCHEMA_CLASS_CONF, {"class_conf_thresholds": limits}),
    ):
        _write_spec(tmp_path / "m.json", schema=schema, middle_look=True, **extra)
        with pytest.raises(ValueError, match="middle_look needs schema"):
            load_detector_spec(hef)
    for bad in (1, "true", None):
        _write_spec(tmp_path / "m.json", schema=SPEC_SCHEMA_MIDDLE_LOOK, middle_look=bad)
        with pytest.raises(ValueError, match="true or false"):
            load_detector_spec(hef)


def test_class_limits_are_read_from_a_schema_that_older_decoders_refuse(tmp_path):
    hef = tmp_path / "m.hef"
    limits = {NAMES[1]: 0.15, NAMES[4]: 0.6}
    _write_spec(tmp_path / "m.json", schema=SPEC_SCHEMA_CLASS_CONF, class_conf_thresholds=limits)
    spec = load_detector_spec(hef)
    assert spec.class_conf_thresholds == limits and spec.logit_offset == 0.0
    assert spec.conf_limits.tolist() == pytest.approx([0.3, 0.15, 0.3, 0.3, 0.6, 0.3])

    _write_spec(
        tmp_path / "m.json",
        schema=SPEC_SCHEMA_CLASS_CONF,
        class_conf_thresholds=limits,
        logit_offset=1.07,
    )
    assert load_detector_spec(hef).logit_offset == 1.07
    # A decoder that does not know the key reads /1 and /2 only, so it refuses the file instead
    # of running every class at the single limit; this one refuses the key under them.
    assert SPEC_SCHEMA_CLASS_CONF not in (SPEC_SCHEMA, SPEC_SCHEMA_OFFSET)
    for schema, extra in ((SPEC_SCHEMA, {}), (SPEC_SCHEMA_OFFSET, {"logit_offset": 0.0})):
        _write_spec(tmp_path / "m.json", schema=schema, class_conf_thresholds=limits, **extra)
        with pytest.raises(ValueError, match="needs schema"):
            load_detector_spec(hef)


@pytest.mark.parametrize(
    ("limits", "why"),
    [
        ({"person": 0.2}, "person"),  # a class the model does not have
        ({NAMES[0]: 0.2, "c9": 0.2}, "c9"),
        ({NAMES[0]: 0.0}, "must be in"),
        ({NAMES[0]: 1.0}, "must be in"),
        ({NAMES[0]: "0.2"}, "must be in"),
        ({NAMES[0]: True}, "must be in"),
        ([0.2] * 6, "object"),
    ],
)
def test_a_sidecar_with_limits_that_cannot_apply_is_refused_when_it_loads(tmp_path, limits, why):
    _write_spec(tmp_path / "m.json", schema=SPEC_SCHEMA_CLASS_CONF, class_conf_thresholds=limits)
    with pytest.raises(ValueError, match=why):
        load_detector_spec(tmp_path / "m.hef")
