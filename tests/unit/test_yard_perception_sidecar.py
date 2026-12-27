"""The Thor reads a sidecar as the Pi does: the same values taken, the same faults refused."""

from __future__ import annotations

import pytest

from backend.src.drivers.ai.yolo26 import load_spec_file
from tests.unit._onnx_fake import write_model
from yard_perception.sidecar import load_sidecar

NAMES = ["person", "pet", "wildlife"]


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"conf_threshold": 0.4, "max_det": 50, "tag": "t"},
        {"schema": "lawnberry-detector/2", "logit_offset": 1.07},
        {"schema": "lawnberry-detector/3", "class_conf_thresholds": {"pet": 0.5}},
        {"schema": "lawnberry-detector/4", "middle_look": True, "logit_offset": 1.07}
        | {"class_conf_thresholds": {"pet": 0.5}},
    ],
)
def test_both_readers_take_the_same_values(tmp_path, keys):
    model = write_model(tmp_path, NAMES, **keys)
    pi = load_spec_file(tmp_path / "yard.json")
    thor = load_sidecar(tmp_path / "yard.json", model)

    assert thor.class_names == pi.class_names
    assert (thor.input_size, thor.conf_threshold, thor.max_det, thor.tag) == (
        pi.input_size,
        pi.conf_threshold,
        pi.max_det,
        pi.tag,
    )
    assert thor.logit_offset == pi.logit_offset
    assert dict(thor.class_limits) == dict(pi.class_conf_thresholds)


@pytest.mark.parametrize(
    "keys",
    [
        {"schema": "lawnberry-detector/9"},
        {"arch": "yolo11"},
        {"input_size": 0},
        {"class_names": []},
        {"class_names": ["person", 3]},
        {"conf_threshold": 1.0},
        {"max_det": True},
        {"logit_offset": 1.0},
        {"schema": "lawnberry-detector/2"},
        {"schema": "lawnberry-detector/2", "logit_offset": 9},
        {"class_conf_thresholds": {}},
        {"schema": "lawnberry-detector/3", "class_conf_thresholds": {"car": 0.5}},
        {"schema": "lawnberry-detector/3", "class_conf_thresholds": {"pet": 0}},
        {"schema": "lawnberry-detector/3", "middle_look": True},
        {"schema": "lawnberry-detector/4", "middle_look": 1},
    ],
)
def test_both_readers_refuse_the_same_faults(tmp_path, keys):
    model = write_model(tmp_path, NAMES, **keys)

    with pytest.raises(ValueError):
        load_spec_file(tmp_path / "yard.json")
    with pytest.raises(ValueError):
        load_sidecar(tmp_path / "yard.json", model)
