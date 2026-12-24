"""``yard_perception.yolo26``: the shared decoder for the Alta and the Thor.

The arithmetic is pinned against a box whose position is known by construction: one cell at a
known grid position with symmetric distances decodes to a box around that cell's centre, and
the same tensors decode to the same box on every host because both call this module.

The class list these tensors index is held to ``workshop/classes.py`` by
``test_class_lists.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from yard_perception.classes import NAMES
from yard_perception.yolo26 import (
    ROLES,
    STRIDES,
    Detection,
    ModelError,
    decode,
    group_outputs,
)

INPUT = 640
NUM_CLASSES = len(NAMES)


def heads(peak: tuple[int, int, int] | None = None, logit: float = 4.0) -> dict[str, np.ndarray]:
    """Six head tensors, with one cell of one level carrying a class logit.

    ``peak`` is ``(stride, row, col)``; every other cell gets a strongly negative logit so the
    threshold has something to reject.
    """
    outputs: dict[str, np.ndarray] = {}
    for stride in STRIDES:
        grid = INPUT // stride
        outputs[f"box{stride}"] = np.zeros((grid, grid, 4), dtype=np.float32)
        scores = np.full((grid, grid, NUM_CLASSES), -12.0, dtype=np.float32)
        if peak is not None and peak[0] == stride:
            _, row, col = peak
            scores[row, col, 7] = logit
            # A box of half a cell either side of the centre: (c+0.5±0.5, r+0.5±0.5) * stride.
            outputs[f"box{stride}"][row, col] = (0.5, 0.5, 0.5, 0.5)
        outputs[f"cls{stride}"] = scores
    return outputs


def test_one_cell_decodes_to_its_box():
    detections = decode(heads((8, 40, 40)), conf=0.25, input_size=INPUT)
    assert len(detections) == 1
    detection = detections[0]
    assert isinstance(detection, Detection)
    assert detection.class_id == 7
    assert detection.score == pytest.approx(1.0 / (1.0 + np.exp(-4.0)), abs=1e-6)
    # centre (40.5, 40.5) grid units, half a cell either way, at stride 8 -> 320..328 px
    assert detection.box == pytest.approx(
        (320 / INPUT, 320 / INPUT, 328 / INPUT, 328 / INPUT), abs=1e-6
    )


@pytest.mark.parametrize("stride", STRIDES)
def test_the_same_box_at_every_stride(stride):
    """A cell at the same place in each level decodes to the same pixel box."""
    grid = INPUT // stride
    detections = decode(heads((stride, grid // 2, grid // 2)), conf=0.25, input_size=INPUT)
    assert len(detections) == 1
    box = detections[0].box
    centre_x = (box[0] + box[2]) / 2 * INPUT
    assert centre_x == pytest.approx(grid // 2 * stride + stride / 2, abs=1e-3)
    assert box[2] - box[0] == pytest.approx(stride / INPUT, abs=1e-6)


def test_a_below_threshold_logit_is_no_detection():
    assert decode(heads((8, 10, 10), logit=-3.0), conf=0.25, input_size=INPUT) == []


def test_the_frame_size_undoes_the_letterbox():
    """A 1280x480 frame is scaled by 0.5 and padded 200 px top and bottom into 640x640.

    The box is one cell at (row 33, col 14) of the stride-8 grid, half a cell either way:
    centre (116, 268) px of the network input, so the box is 112..120 by 264..272. Undoing the
    letterbox gives 224..240 px of the frame's width and 128..144 px of its height.
    """
    outputs = heads((8, 33, 14))
    detections = decode(outputs, conf=0.25, input_size=INPUT, frame_size=(1280, 480))
    assert len(detections) == 1
    x1, y1, x2, y2 = detections[0].box
    assert (x1, x2) == pytest.approx((224 / 1280, 240 / 1280), abs=1e-6)
    assert (y1, y2) == pytest.approx((128 / 480, 144 / 480), abs=1e-6)


def test_group_outputs_maps_the_six_tensors_by_shape():
    details = [
        {"name": f"one2one_cv2_{index}", "shape": [1, INPUT // stride, INPUT // stride, 4]}
        for index, stride in enumerate(STRIDES)
    ] + [
        {
            "name": f"one2one_cv3_{index}",
            "shape": [1, INPUT // stride, INPUT // stride, NUM_CLASSES],
        }
        for index, stride in enumerate(STRIDES)
    ]
    roles = group_outputs(details, input_size=INPUT)
    assert roles == {
        "box8": 0,
        "box16": 1,
        "box32": 2,
        "cls8": 3,
        "cls16": 4,
        "cls32": 5,
    }
    assert set(roles) == set(ROLES)


def test_group_outputs_raises_on_five_tensors_and_names_what_it_saw():
    details = [
        {"name": "one2one_cv2_0", "shape": [1, 80, 80, 4]},
        {"name": "one2one_cv2_1", "shape": [1, 40, 40, 4]},
        {"name": "one2one_cv3_0", "shape": [1, 80, 80, NUM_CLASSES]},
        {"name": "one2one_cv3_1", "shape": [1, 40, 40, NUM_CLASSES]},
        {"name": "one2one_cv3_2", "shape": [1, 20, 20, NUM_CLASSES]},
    ]
    with pytest.raises(ModelError) as caught:
        group_outputs(details, input_size=INPUT)
    message = str(caught.value)
    assert "box32" in message
    for name in ("one2one_cv2_0", "one2one_cv3_2"):
        assert name in message


def test_decode_refuses_outputs_without_a_level():
    outputs = heads((8, 40, 40))
    del outputs["cls32"]
    with pytest.raises(ModelError, match="stride 32"):
        decode(outputs, conf=0.25, input_size=INPUT)


def test_a_bad_threshold_is_refused():
    with pytest.raises(ValueError, match="conf"):
        decode(heads(), conf=1.5)
    with pytest.raises(ValueError, match="max_det"):
        decode(heads(), conf=0.25, max_det=0)


def test_max_det_bounds_the_answer():
    outputs = heads()
    for stride in STRIDES:
        # Every cell confident and carrying a box of half a cell either way: the cap has to bind.
        outputs[f"cls{stride}"][:] = 3.0
        outputs[f"box{stride}"][:] = (0.25, 0.25, 0.25, 0.25)
    detections = decode(outputs, conf=0.25, input_size=INPUT, max_det=5)
    assert len(detections) == 5
    assert all(detections[i].score >= detections[i + 1].score for i in range(4))


def test_the_batched_tensor_shape_decodes_the_same_box():
    """A real interpreter reports (1, H, W, C); the decoder must not treat the batch as a grid."""
    batched = {role: tensor[np.newaxis] for role, tensor in heads((8, 40, 40)).items()}
    assert batched["box8"].shape == (1, 80, 80, 4)
    detections = decode(batched, conf=0.25, input_size=INPUT)
    assert len(detections) == 1
    assert detections[0].class_id == 7
    assert detections[0].box == pytest.approx(
        (320 / INPUT, 320 / INPUT, 328 / INPUT, 328 / INPUT), abs=1e-6
    )
