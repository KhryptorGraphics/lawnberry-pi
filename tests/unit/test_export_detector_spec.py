"""``workshop/export_detector.py spec`` without ``--hef``: the sidecar of the ONNX itself."""

from __future__ import annotations

import pytest

from backend.src.drivers.ai.yolo26 import load_spec_file
from workshop import export_detector
from yard_perception.sidecar import load_sidecar


@pytest.fixture
def onnx(monkeypatch, tmp_path):
    monkeypatch.setattr(export_detector, "class_names_from", lambda path: ["person", "pet"])
    model = tmp_path / "best.onnx"
    model.write_bytes(b"stand-in ONNX bytes")
    return model


def test_without_a_hef_the_sidecar_is_the_onnxs_own(onnx, tmp_path):
    out = tmp_path / "best.json"
    args = ["spec", "--names-from", str(onnx), "--tag", "yard9", "--out", str(out)]

    assert export_detector.main(args) == 0

    thor = load_sidecar(out, onnx)  # binds it to these bytes
    assert (thor.class_names, thor.tag) == (("person", "pet"), "yard9")
    assert load_spec_file(out).class_names == ("person", "pet")


def test_names_from_weights_cannot_make_a_sidecar_of_an_onnx(onnx, tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")

    with pytest.raises(SystemExit, match="must be an .onnx"):
        export_detector.main(
            ["spec", "--names-from", str(weights), "--tag", "t", "--out", str(tmp_path / "x.json")]
        )
