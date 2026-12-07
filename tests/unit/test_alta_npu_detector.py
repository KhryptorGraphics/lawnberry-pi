"""The detector's selection rules and its model checks, without the interpreter.

The interpreter itself runs only on the Alta's NPU; its measurements are in
plan/2026-12-04-completion/RESULTS.md (WP4).
"""

from __future__ import annotations

import math

import pytest

from alta_npu.detector import Detection, ModelError, output_roles, read_labels, select
from alta_npu.stream import WireDetection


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
