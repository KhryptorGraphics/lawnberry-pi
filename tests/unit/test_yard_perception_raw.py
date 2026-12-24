"""The two layouts a YOLO26 export actually produces, and their decoders.

Measured 2026-12-10: Ultralytics' own ``format="onnx"`` writes the raw head
``(1, 84, 8400)`` for a COCO model, and decoding it reproduced ``YOLO(...).predict()`` to under a
pixel on the same frame (top box ``[668.3, 394.9, 809.5, 880.3]`` at ``0.923``). This repo's
``export_hailo_onnx`` writes the end-to-end tensor ``(1, 1000, 6)``. Neither produces the six
head tensors ``group_outputs`` expects, which is why these decoders exist.
"""

from __future__ import annotations

import numpy as np
import pytest

from yard_perception.yolo26 import (
    ModelError,
    decode_end2end,
    decode_raw_head,
    detect_layout,
)

NC = 2


def _raw(rows: list[list[float]], anchors: int) -> np.ndarray:
    """A raw head ``(1, 4 + nc, anchors)`` from per-anchor ``[cx, cy, w, h, s0, s1]``."""
    table = np.zeros((4 + NC, anchors), dtype=np.float32)
    for i, row in enumerate(rows):
        table[:, i] = row
    return table[None]


def test_the_two_real_shapes_are_told_apart():
    """The measured shapes, batched and not: the column count is what separates them."""
    assert detect_layout((1, 84, 8400)) == "raw"
    assert detect_layout((84, 8400)) == "raw"
    assert detect_layout((1, 30, 8400)) == "raw"
    assert detect_layout((1, 1000, 6)) == "end2end"
    assert detect_layout((1000, 6)) == "end2end"
    # A 2-class raw head is also (6, anchors); read as raw, which is what such an export is.
    assert detect_layout((1, 6, 8400)) == "raw"


def test_a_raw_head_decodes_centre_form_into_input_fractions():
    """The raw head carries ``cx, cy, w, h`` in input pixels, which is what the measurement
    showed: the top COCO row reproduced ``YOLO(...).predict()`` once mapped back through the
    letterbox. Here the box is already in input space, so no letterbox is involved."""
    out = _raw([[500, 400, 100, 80, 0.0, 0.923]], anchors=1)
    (det,) = decode_raw_head(out, nc=NC, conf=0.25)
    assert det.class_id == 1
    assert det.score == pytest.approx(0.923, abs=1e-6)
    assert det.box == pytest.approx((450 / 640, 360 / 640, 550 / 640, 440 / 640), abs=1e-6)


def test_a_raw_head_keeps_the_best_of_two_overlapping_boxes():
    out = _raw(
        [
            [320, 320, 64, 64, 0.90, 0.0],
            [322, 321, 64, 64, 0.60, 0.0],  # nearly the same box, lower score
            [100, 100, 32, 32, 0.0, 0.80],  # a different class, far away
        ],
        anchors=3,
    )
    found = decode_raw_head(out, nc=NC, conf=0.25)
    assert [(d.class_id, round(d.score, 2)) for d in found] == [(0, 0.9), (1, 0.8)]


def test_frame_size_maps_a_square_letterbox_back_to_source_fractions():
    """810x1080 through a 640 square: scale 0.5926, 80 px of side padding, no vertical pad."""
    out = _raw([[500, 400, 100, 80, 0.0, 0.9]], anchors=1)
    (det,) = decode_raw_head(out, nc=NC, conf=0.25, frame_size=(810, 1080))
    scale = 640 / 1080  # the limiting side
    pad_x = (640 - 810 * scale) / 2
    expect = (
        (450 - pad_x) / scale / 810,
        (360 - 0) / scale / 1080,
        (550 - pad_x) / scale / 810,
        (440 - 0) / scale / 1080,
    )
    assert det.box == pytest.approx(expect, abs=1e-6)
    # Without frame_size the same tensor stays in input fractions, unchanged.
    (plain,) = decode_raw_head(out, nc=NC, conf=0.25)
    assert plain.box == pytest.approx((450 / 640, 360 / 640, 550 / 640, 440 / 640), abs=1e-6)


def test_a_raw_head_below_the_threshold_is_an_empty_frame():
    out = _raw([[320, 320, 64, 64, 0.10, 0.0]], anchors=1)
    assert decode_raw_head(out, nc=NC, conf=0.25) == []


def test_an_end2end_row_decodes_as_written():
    # Input-space pixels, which is what the graph emits; the host undoes its letterbox.
    out = np.array([[[468.0, 293.0, 610.0, 581.0, 0.926, 0]]], dtype=np.float32)
    (det,) = decode_end2end(out, conf=0.25)
    assert det.class_id == 0
    assert det.score == pytest.approx(0.926, abs=1e-6)
    assert det.box == pytest.approx((468 / 640, 293 / 640, 610 / 640, 581 / 640), abs=1e-6)


def test_end2end_rows_are_ordered_by_score_and_capped():
    out = np.array(
        [[[10, 10, 20, 20, 0.4, 0], [30, 30, 40, 40, 0.9, 1], [50, 50, 60, 60, 0.2, 0]]],
        dtype=np.float32,
    )
    found = decode_end2end(out, conf=0.25, max_det=1)
    assert [round(d.score, 2) for d in found] == [0.9]


def test_a_wrong_shape_is_refused_by_name():
    with pytest.raises(ModelError, match="raw head"):
        decode_raw_head(np.zeros((3, 10), dtype=np.float32), nc=NC, conf=0.25)
    with pytest.raises(ModelError, match="end-to-end"):
        decode_end2end(np.zeros((1, 4, 7), dtype=np.float32), conf=0.25)
