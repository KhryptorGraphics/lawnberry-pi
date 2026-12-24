"""The detector's selection rules and its model checks, without the interpreter.

The interpreter itself runs only on the Alta's NPU; its measurements are in
plan/2026-12-04-completion/RESULTS.md (WP4).
"""

from __future__ import annotations

import json
import math
import sys
import types
import zipfile

import pytest

from alta_npu.detector import (
    Detection,
    Detector,
    ModelError,
    _check_input_dtype,
    _yard_roles,
    output_roles,
    read_labels,
    select,
)
from alta_npu.stream import WireDetection
from tests.unit._yard_tflite_fake import heads, interpreter
from yard_perception.classes import COCO_NAMES, NAMES
from yard_perception.names import fitting_names, which_list


def _details(**shapes):
    shapes = {
        "TFLite_Detection_PostProcess": [1, 100, 4],
        "TFLite_Detection_PostProcess:1": [1, 100],
        "TFLite_Detection_PostProcess:2": [1, 100],
        "TFLite_Detection_PostProcess:3": [1],
        **shapes,
    }
    return [
        {"name": name, "index": 300 + i, "shape": shape}
        for i, (name, shape) in enumerate(shapes.items())
    ]


def test_the_outputs_are_found_by_name():
    assert output_roles(_details()) == {"boxes": 300, "classes": 301, "scores": 302, "count": 303}


def test_a_model_without_the_postprocess_outputs_is_refused():
    details = [d for d in _details() if not d["name"].endswith(":2")]
    with pytest.raises(ModelError, match="no scores output"):
        output_roles(details)


@pytest.mark.parametrize(
    "shapes, words",
    [
        ({"TFLite_Detection_PostProcess": [1, 100, 5]}, "boxes output"),
        ({"TFLite_Detection_PostProcess:1": [1, 50]}, "classes output"),
        ({"TFLite_Detection_PostProcess:3": [1, 1]}, "count output"),
    ],
)
def test_a_model_with_other_shapes_is_refused(shapes, words):
    with pytest.raises(ModelError, match=words):
        output_roles(_details(**shapes))


BOXES = [
    [0.1, 0.2, 0.5, 0.6],
    [0.0, 0.0, 1.0, 1.0],
    [0.3, 0.3, 0.4, 0.4],
    [0.2, 0.2, 0.9, 0.9],
]


def test_only_scores_at_or_above_the_threshold_are_kept_best_first():
    found = select(BOXES, [0, 17, 2, 0], [0.55, 0.4, 0.39, 0.91], 4, min_score=0.4)
    assert [(d.class_id, d.score) for d in found] == [(0, 0.91), (0, 0.55), (17, 0.4)]


def test_rows_past_the_reported_count_are_not_read():
    assert select(BOXES, [0, 0, 0, 0], [0.9, 0.9, 0.9, 0.9], 2, min_score=0.4) == select(
        BOXES[:2], [0, 0], [0.9, 0.9], 2, min_score=0.4
    )
    assert select(BOXES, [0] * 4, [0.9] * 4, 99, min_score=0.4) == select(
        BOXES, [0] * 4, [0.9] * 4, 4, min_score=0.4
    )
    assert select(BOXES, [0] * 4, [0.9] * 4, math.nan, min_score=0.4) == []


def test_at_most_sixteen_are_kept():
    found = select(
        [[0.1, 0.1, 0.2, 0.2]] * 40, [1] * 40, [0.5 + i / 100 for i in range(40)], 40, min_score=0.4
    )
    assert len(found) == 16 and found[0].score == pytest.approx(0.89)


@pytest.mark.parametrize(
    "box, label, score",
    [
        ([0.1, 0.1, 0.2, math.nan], 1, 0.9),  # a non-finite side
        ([0.5, 0.1, 0.4, 0.2], 1, 0.9),  # no height
        ([0.1, 0.1, 0.2, 0.2], 300, 0.9),  # a class the datagram cannot carry
        ([0.1, 0.1, 0.2, 0.2], 1.5, 0.9),  # not a class index
        ([0.1, 0.1, 0.2, 0.2], 1, math.nan),  # no score
    ],
)
def test_a_row_that_cannot_be_true_is_dropped(box, label, score):
    assert select([box], [label], [score], 1, min_score=0.4) == []


def test_boxes_are_clamped_to_the_frame():
    (found,) = select([[-0.2, 0.5, 1.3, 1.0]], [0], [0.8], 1, min_score=0.4)
    assert found.box == (0.0, 0.5, 1.0, 1.0)


def test_the_wire_form_is_percent_and_sixteen_bit_sides():
    det = Detection(class_id=0, score=0.876, box=(0.0, 0.25, 0.5, 1.0))
    assert det.wire() == WireDetection(0, 88, (0, 16384, 32768, 65535))


def test_labels_are_read_by_line_number(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("person\nbicycle\nn/a\ntraffic light\n")
    assert read_labels(str(path)) == ["person", "bicycle", "n/a", "traffic light"]


# --------------------------------------------------------------------------------------
# Which head the loaded model has: the yard YOLO26 tensors, or the COCO postprocess
# --------------------------------------------------------------------------------------
def yard_details(input_size: int = 640, classes: int = 26) -> list[dict]:
    strides = (8, 16, 32)
    return [
        {"name": f"one2one_cv2_{i}", "shape": [1, input_size // s, input_size // s, 4]}
        for i, s in enumerate(strides)
    ] + [
        {"name": f"one2one_cv3_{i}", "shape": [1, input_size // s, input_size // s, classes]}
        for i, s in enumerate(strides)
    ]


def test_a_yard_model_is_recognised_by_its_six_head_tensors():
    roles = _yard_roles(yard_details(), 640)
    assert roles is not None
    assert set(roles) == {"box8", "cls8", "box16", "cls16", "box32", "cls32"}


def test_the_coco_postprocess_model_is_not_a_yard_model():
    """The shipped COCO model keeps the postprocess path: it has no six head tensors."""
    details = [
        {"name": "TFLite_Detection_PostProcess", "shape": [1, 10, 4]},
        {"name": "TFLite_Detection_PostProcess:1", "shape": [1, 10]},
        {"name": "TFLite_Detection_PostProcess:2", "shape": [1, 10]},
        {"name": "TFLite_Detection_PostProcess:3", "shape": [1]},
    ]
    assert _yard_roles(details, 320) is None
    # ... and the postprocess roles are what it does have.
    assert output_roles(
        [{"name": d["name"], "shape": d["shape"], "index": i} for i, d in enumerate(details)]
    ) == {"boxes": 0, "classes": 1, "scores": 2, "count": 3}


def test_the_decision_does_not_depend_on_a_name():
    """Renamed outputs still decode: the geometry is the signature, not the exporter's names."""
    renamed = [
        {"name": f"PartitionedCall:{i}", "shape": detail["shape"]}
        for i, detail in enumerate(yard_details())
    ]
    assert _yard_roles(renamed, 640) is not None


def test_a_rectangular_export_is_not_accepted():
    """A 640x480 head would place every box at the wrong scale."""
    details = yard_details(input_size=480)
    assert _yard_roles(details, 640) is None


def test_the_yard_model_may_be_fed_float_or_uint8():
    """`int8=False` exports a float32 input; a quantised export of the same head still works."""
    _check_input_dtype("float32", yard=True)
    _check_input_dtype("uint8", yard=True)


def test_the_coco_model_still_requires_uint8():
    """The COCO contract is unchanged: a float COCO model was never supported."""
    _check_input_dtype("uint8", yard=False)
    with pytest.raises(ModelError, match="float32"):
        _check_input_dtype("float32", yard=False)


def test_an_int8_input_is_refused_by_name():
    with pytest.raises(ModelError, match="int8"):
        _check_input_dtype("int8", yard=True)


# --------------------------------------------------------------------------------------
# The whole Detector on a TFLite interpreter
# --------------------------------------------------------------------------------------
def _runtime(monkeypatch, cls: type) -> None:
    """``cls`` as the NPU root's ``tflite_runtime.interpreter.Interpreter``."""
    module = types.ModuleType("tflite_runtime.interpreter")
    module.Interpreter = cls
    monkeypatch.setitem(sys.modules, "tflite_runtime", types.ModuleType("tflite_runtime"))
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", module)
    sys.modules["tflite_runtime"].interpreter = module


def _detector(monkeypatch, tmp_path, outputs, *, lines: list[str] | None, metadata=None):
    """A Detector on ``outputs``: the model file, maybe carrying names, and maybe a labels file."""
    _runtime(monkeypatch, interpreter(outputs))
    model = tmp_path / "model.tflite"
    model.write_bytes(b"\x1c\x00\x00\x00TFL3" + bytes(64))
    if metadata is not None:  # what Ultralytics appends to the file it exports
        with zipfile.ZipFile(model, "a") as archive:
            archive.writestr("metadata.json", json.dumps({"names": dict(enumerate(metadata))}))
    labels = tmp_path / "labels.txt"
    if lines is not None:
        labels.write_text("".join(f"{line}\n" for line in lines))
    return Detector(
        str(model), labels=str(labels), delegate="cpu", teflon_library="", cpu_threads=1
    )


def test_the_yard_head_tensors_are_read_by_their_tensor_index(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    image_module = pytest.importorskip("PIL.Image")
    detector = _detector(monkeypatch, tmp_path, heads(61, class_id=60), lines=list(NAMES))

    found, _ms = detector.infer_image(image_module.new("RGB", (640, 480)), min_score=0.4)

    assert [(d.class_id, d.box) for d in found] == [(60, (0.5, 0.5, 0.5125, 0.5125))]


def test_the_models_own_names_come_before_the_labels_file(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    own = ["person", "pet", "limbs", "rock", "tree"]
    detector = _detector(monkeypatch, tmp_path, heads(5, class_id=2), lines=None, metadata=own)

    assert (detector.names, detector.names_problem) == (own, None)


@pytest.mark.parametrize(
    "classes, lines, why",
    [
        # A COCO YOLO26 export beside the yard's list: its "car" would be called "wildlife".
        (80, list(NAMES), "61 names for a model of 80 classes"),
        # The list of before ``limbs`` beside the 61-class model.
        (61, list(NAMES[:60]), "60 names for a model of 61 classes"),
    ],
)
def test_a_labels_file_that_is_not_the_models_names_nothing(
    monkeypatch, tmp_path, classes, lines, why
):
    pytest.importorskip("numpy")
    detector = _detector(monkeypatch, tmp_path, heads(classes), lines=lines)

    assert (detector.names, detector.names_problem) == ([], why)


def test_the_yard_list_cannot_name_a_coco_ssd_model():
    """The SSD postprocess says no class count; a yard list beside it is still not its list."""
    why = "the yard list cannot name an SSD model's classes"
    assert fitting_names(list(NAMES), None) == ([], why)
    assert fitting_names(list(COCO_NAMES) + [""], None) == (list(COCO_NAMES), None)
    assert (which_list(COCO_NAMES), which_list(NAMES), which_list(NAMES[:26])) == (
        "coco",
        "yard",
        "yard",
    )
    assert which_list(["car"]) is None and which_list([]) is None
