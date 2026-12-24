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
    SPEC_SCHEMA_OFFSET,
    DetectorSpec,
    decode_yolo26,
    letterbox_params,
    load_detector_spec,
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
