"""The Thor's semantic detector: a TFLite model's tensors and names, and an ONNX export with its
sidecar."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from tests.unit._onnx_fake import onnxruntime, write_model
from tests.unit._yard_tflite_fake import heads, interpreter
from thor.stereo_sense import detector as thor_detector
from yard_perception.classes import NAMES

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
GRID = np.full((24, 32), 2000, dtype=np.uint16)


def _detector(monkeypatch, tmp_path, *, classes: int = 61, names: list[str] | None = None):
    monkeypatch.setattr(
        thor_detector,
        "load_interpreter_class",
        lambda: interpreter(heads(classes, class_id=7)),
    )
    labels = tmp_path / "labels.txt"
    labels.write_text("\n".join(names or [f"name{i}" for i in range(classes)]) + "\n")
    model = tmp_path / "model.tflite"
    model.write_bytes(b"TFL3 without embedded names")
    return thor_detector.Detector(model, labels, min_score=0.4)


def test_the_head_tensors_are_read_by_their_tensor_index(monkeypatch, tmp_path):
    (found,) = _detector(monkeypatch, tmp_path).detect(FRAME, GRID)

    assert found["label"] == "name7"
    assert found["bbox"] == [0.5, 0.5, 0.5125, 0.5125]  # x1, y1, x2, y2
    assert found["distance_m"] == 2.0


def test_a_labels_file_that_is_not_the_models_names_nothing(monkeypatch, tmp_path):
    detector = _detector(monkeypatch, tmp_path, names=[f"name{i}" for i in range(60)])

    (found,) = detector.detect(FRAME, GRID)

    assert found["label"] == "class 7"
    assert detector.names_problem == "60 names for a model of 61 classes"


# -- the ONNX export with its sidecar ----------------------------------------------------------


def _onnx(monkeypatch, tmp_path, rows, *, names=None, seen=None, **sidecar):
    pytest.importorskip("cv2")  # the letterbox is OpenCV's; CI installs none
    names = list(names or NAMES)
    fake = onnxruntime(rows, names=names, seen=seen)
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: fake)
    return thor_detector.OnnxDetector(write_model(tmp_path, names, **sidecar))


def test_onnx_boxes_come_back_through_the_letterbox_to_the_raw_picture(monkeypatch, tmp_path):
    # A 640x480 picture sits under an 80 px bar in the square input.
    detector = _onnx(monkeypatch, tmp_path, [[64, 80 + 48, 128, 80 + 96, 0.9, 0]])

    (found,) = detector.detect(FRAME, GRID)

    assert found["label"] == "person" and found["score"] == 0.9
    assert found["bbox"] == [0.1, 0.1, 0.2, 0.2]
    assert found["distance_m"] == 2.0


def test_the_picture_goes_in_as_rgb_between_the_trainings_grey_bars(monkeypatch, tmp_path):
    seen: list = []
    blue = np.zeros((480, 640, 3), dtype=np.uint8)
    blue[..., 0] = 255  # BGR

    _onnx(monkeypatch, tmp_path, [], seen=seen).boxes(blue)

    (tensor,) = seen
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor[0, :, 0, 0] == pytest.approx([114 / 255] * 3)
    assert tensor[0, :, 320, 320].tolist() == [0.0, 0.0, 1.0]  # RGB


def test_the_sidecars_class_limits_and_offset_decide_what_is_reported(monkeypatch, tmp_path):
    rows = [
        [100, 100, 140, 140, 0.30, 0],  # person 0.54 after the offset: over 0.5
        [200, 100, 240, 140, 0.20, 0],  # person 0.40: under
        [300, 100, 340, 140, 0.10, 1],  # pet 0.23: over its own 0.2
        [400, 100, 440, 140, 0.05, 1],  # pet 0.13: under
    ]
    detector = _onnx(
        monkeypatch,
        tmp_path,
        rows,
        schema="lawnberry-detector/3",
        conf_threshold=0.5,
        class_conf_thresholds={"pet": 0.2},
        logit_offset=1.0,
    )

    found = detector.detect(FRAME, GRID)

    assert [(f["label"], f["score"]) for f in found] == [("person", 0.538), ("pet", 0.232)]


def test_rows_the_pi_would_refuse_the_result_for_are_not_reported(monkeypatch, tmp_path):
    rows = [
        [float("nan"), 100, 140, 140, 0.9, 0],
        [100, 10, 140, 60, 0.9, 0],  # wholly in the top bar: empty in the picture
        [140, 100, 100, 140, 0.9, 0],  # reversed
        [100, 100, 140, 140, 0.9, 99],  # no such class
        [100, 100, 140, 140, 0.8, 0],
    ]

    found = _onnx(monkeypatch, tmp_path, rows).detect(FRAME, GRID)

    assert [f["score"] for f in found] == [0.8]


def test_a_sidecar_of_another_file_is_refused_by_name(monkeypatch, tmp_path):
    model = write_model(tmp_path, list(NAMES))
    model.write_bytes(b"another export")

    with pytest.raises(thor_detector.ModelError, match="not the sidecar of yard.onnx"):
        thor_detector.OnnxDetector(model)


def test_a_hefs_sidecar_is_not_taken_for_the_onnx(monkeypatch, tmp_path):
    model = write_model(tmp_path, list(NAMES), hef_sha256="ab" * 32)
    sidecar = tmp_path / "yard.json"
    document = json.loads(sidecar.read_text())
    del document["onnx_sha256"]
    sidecar.write_text(json.dumps(document))

    with pytest.raises(thor_detector.ModelError, match="HEF's sidecar"):
        thor_detector.OnnxDetector(model)


def test_a_model_and_a_sidecar_that_disagree_on_a_name_are_refused(monkeypatch, tmp_path):
    own = list(NAMES)
    own[2] = "car"
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: onnxruntime([], names=own))

    with pytest.raises(thor_detector.ModelError, match="class 2 is 'car' in yard.onnx"):
        thor_detector.OnnxDetector(write_model(tmp_path, list(NAMES)))


def test_a_missing_model_and_an_unknown_kind_are_named(tmp_path):
    with pytest.raises(thor_detector.ModelError, match="nope.onnx does not exist"):
        thor_detector.OnnxDetector(tmp_path / "nope.onnx")
    with pytest.raises(thor_detector.ModelError, match="best.pt is neither"):
        thor_detector.open_detector(
            tmp_path / "best.pt",
            labels_path=tmp_path / "labels",
            sidecar_path=None,
            min_score=0.4,
            threads=1,
        )


@pytest.mark.parametrize(
    ("names", "opset", "why"),
    [
        (["person", "car"], 17, "class 1 is 'car' in the model and 'pet'"),
        (list(NAMES), 20, "opset 20, not the 17"),
    ],
)
def test_the_installers_check_names_what_does_not_match(monkeypatch, tmp_path, names, opset, why):
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: onnxruntime([], names=names))
    fake_onnx = SimpleNamespace(
        load=lambda path, load_external_data: SimpleNamespace(
            opset_import=[SimpleNamespace(domain="", version=opset)]
        )
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    model = write_model(tmp_path, names)

    with pytest.raises(thor_detector.ModelError, match=why):
        thor_detector.check_model(model, tmp_path / "yard.json")


def test_the_installers_check_takes_the_repositorys_export(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    monkeypatch.setattr(
        thor_detector, "load_onnxruntime", lambda: onnxruntime([], names=list(NAMES[:60]))
    )
    opsets = [SimpleNamespace(domain="ai.onnx", version=17)]
    fake_onnx = SimpleNamespace(
        load=lambda p, load_external_data: SimpleNamespace(opset_import=opsets)
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    model = write_model(tmp_path, list(NAMES[:60]))

    assert thor_detector.check_model(model, tmp_path / "yard.json").startswith(
        "60 yard classes, opset 17"
    )


# -- ranging a raw box in the rectified grid ---------------------------------------------------


def test_a_raw_box_is_ranged_where_the_rectified_picture_shows_it():
    grid = np.full((24, 32), 1000, dtype=np.uint16)
    grid[:, 16:] = 3000
    box = (0.1, 0.1, 0.5, 0.3)  # ymin, xmin, ymax, xmax: in the left half

    assert thor_detector.range_for_box(box, grid) == 1.0
    assert thor_detector.range_for_box(box, grid, lambda x, y: (x + 0.5, y)) == 3.0
    # Moved off the picture the grid is of: no range, never a border cell's.
    assert thor_detector.range_for_box(box, grid, lambda x, y: (x + 2.0, y)) is None
