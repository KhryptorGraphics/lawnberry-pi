"""``workshop/export_detector.py tflite``: the export must prove it carries the six heads.

Whether Ultralytics' own TFLite export, or the ``onnx2tf`` fallback, preserves the ``one2one``
head is a property of the exporter version - so the command inspects the exported model's
outputs before it accepts them, and the inspection is what these tests pin. No TensorFlow is
needed: the check takes the interpreter's output details, which is the only thing it reads.
"""

from __future__ import annotations

import pytest

from workshop.export_detector import TFLITE_HEAD_MARKERS, missing_tflite_heads
from yard_perception.classes import NAMES

INPUT = 640
NUM_CLASSES = len(NAMES)


def details(names: list[str] | None = None, classes: int = NUM_CLASSES) -> list[dict]:
    """The six head tensors as a TFLite interpreter reports them."""
    strides = (8, 16, 32)
    names = names or [f"one2one_cv2_{i}" for i in range(3)] + [f"one2one_cv3_{i}" for i in range(3)]
    out = [
        {"name": names[i], "shape": [1, INPUT // stride, INPUT // stride, 4]}
        for i, stride in enumerate(strides)
    ]
    out += [
        {"name": names[3 + i], "shape": [1, INPUT // stride, INPUT // stride, classes]}
        for i, stride in enumerate(strides)
    ]
    return out


def test_a_complete_export_passes():
    assert missing_tflite_heads(details()) == []


def test_the_markers_are_the_two_head_convolutions():
    assert TFLITE_HEAD_MARKERS == ("one2one_cv2", "one2one_cv3")


def test_five_tensors_are_refused_with_the_reason():
    short = details()[:-1]
    problems = missing_tflite_heads(short)
    assert problems and "cls32" in problems[0]


def test_six_tensors_without_a_head_name_are_refused():
    """A six-output model that is not the YOLO26 head must not be accepted by shape alone."""
    renamed = details([f"output_{i}" for i in range(6)])
    problems = missing_tflite_heads(renamed)
    assert problems and "one2one" in problems[0]


def test_the_ssd_postprocess_head_is_refused():
    """The COCO SSDLite model's outputs are not six head tensors."""
    ssd = [
        {"name": "TFLite_Detection_PostProcess", "shape": [1, 10, 4]},
        {"name": "TFLite_Detection_PostProcess:1", "shape": [1, 10]},
        {"name": "TFLite_Detection_PostProcess:2", "shape": [1, 10]},
        {"name": "TFLite_Detection_PostProcess:3", "shape": [1]},
    ]
    assert missing_tflite_heads(ssd)


def test_a_wrong_input_size_is_refused():
    """The strides are read from the grid, so a 640 export checked as 320 has no roles."""
    assert missing_tflite_heads(details(), input_size=320)


def test_the_command_refuses_a_run_without_weights(tmp_path, monkeypatch):
    from workshop import export_detector

    monkeypatch.setattr(export_detector, "LB", tmp_path)
    with pytest.raises(SystemExit, match="no weights"):
        export_detector.main(["tflite", "--tag", "yard1"])
