"""``workshop/export_detector.py tflite``: the Alta's model ends at the six head tensors, and its
numbers are the ONNX's.

The last test runs the whole command. It needs the training environment of a GPU machine
(``docs/gpu-machines.md``) and is skipped in CI, which has neither PyTorch nor TensorFlow.
"""

from __future__ import annotations

import pytest

from workshop import export_detector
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
    monkeypatch.setenv("LB", str(tmp_path))
    with pytest.raises(SystemExit, match="no weights"):
        export_detector.main(["tflite", "--tag", "yard1"])


def test_the_command_exports_the_run_and_writes_its_classes(tmp_path, monkeypatch, capsys):
    """It used to stop after looking for the weights: no model, and no word about it."""
    weights = tmp_path / "data" / "models" / "yolo26s_yard1" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    model = weights.with_name("best_float32.tflite")

    def exported(best, imgsz):
        assert (best, imgsz) == (weights, 640)
        model.write_bytes(b"model")
        return model

    monkeypatch.setenv("LB", str(tmp_path))
    monkeypatch.setattr(export_detector, "export_tflite", exported)
    monkeypatch.setattr(export_detector, "class_names_from", lambda path: ["person", "hose"])

    assert export_detector.main(["tflite", "--tag", "yard1"]) == 0

    assert model.with_name("yard_classes.txt").read_text() == "person\nhose\n"
    assert str(model) in capsys.readouterr().out


def test_a_conversion_with_other_numbers_is_not_kept(tmp_path, monkeypatch):
    best = tmp_path / "best.pt"
    best.write_bytes(b"weights")
    uv = tmp_path / "uv"  # stands in for the converter: writes a model where it is told to
    uv.write_text(
        '#!/bin/sh\nfor folder; do :; done\necho model > "$folder/heads_float32.tflite"\n'
    )
    uv.chmod(0o755)
    monkeypatch.setattr(export_detector, "find_uv", lambda: str(uv))
    monkeypatch.setattr(export_detector, "export_hailo_onnx", lambda *_: None)
    monkeypatch.setattr(export_detector, "cut_at_heads", lambda *_: None)
    monkeypatch.setattr(export_detector, "tflite_details", lambda path: details())
    monkeypatch.setattr(export_detector, "largest_difference", lambda *_: 0.5)

    with pytest.raises(SystemExit, match="0.5 apart"):
        export_detector.export_tflite(best, INPUT)

    assert list(tmp_path.glob("*.tflite")) == []


def test_the_whole_command_makes_a_model_and_leaves_the_onnx_in_use(tmp_path, monkeypatch):
    pytest.importorskip("tensorflow")
    YOLO = pytest.importorskip("ultralytics").YOLO
    weights = tmp_path / "data" / "models" / "yolo26s_t" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    YOLO("yolo26n.yaml").save(weights)  # untrained: 80 classes, numbers all the same
    weights.with_suffix(".onnx").write_text("in use")
    monkeypatch.setenv("LB", str(tmp_path))

    assert export_detector.main(["tflite", "--tag", "t", "--imgsz", "320"]) == 0

    model = weights.with_name("best_320.tflite")
    assert missing_tflite_heads(export_detector.tflite_details(model), 320) == []
    assert weights.with_suffix(".onnx").read_text() == "in use"
