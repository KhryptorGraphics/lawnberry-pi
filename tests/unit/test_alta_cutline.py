"""The Alta's cut-line segmenter: the LBCL v1 sender, the sidecar and the per-cell classes, and
the service loop running it beside the detector or without one.

The interpreter is a fake with the tensor details the exporter's uint8 graph has
(``workshop/export_cutline.py``): ``tflite_runtime`` exists only in the NPU root on the Alta.
"""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from alta_npu import __main__ as alta_main
from alta_npu import cutline_stream, feed
from alta_npu import service as service_module
from alta_npu.config import Config, ConfigError, parse
from alta_npu.cutline import (
    CONFIDENCE_EDGES,
    CutlineError,
    CutlineModel,
    Segmentation,
    classify,
    model_id,
    parse_sidecar,
    quantize,
    read_sidecar,
)
from alta_npu.service import Service

KEY = hashlib.sha256(b"placeholder_value").digest()
SHA = "a1b2c3d4" + "0" * 56
SIDECAR = {
    "schema": "lawnberry-cutline/1",
    "tag": "pre_wide",
    "trained": True,
    "class_names": ["cut", "uncut", "not_grass"],
}


# -- the wire ------------------------------------------------------------------------------------


def test_a_grid_round_trips_and_its_length_is_fixed_by_its_size():
    codes = [i % 3 for i in range(7 * 5)]
    levels = [i % 4 for i in range(7 * 5)]
    data = cutline_stream.pack(
        KEY,
        boot_id=7,
        seq=1,
        frame_mono_ms=99,
        infer_ms=8,
        npu=True,
        trained=False,
        model_id=0xA1B2C3D4,
        rows=7,
        cols=5,
        codes=codes,
        levels=levels,
    )
    assert len(data) == cutline_stream.datagram_length(7, 5) == 32 + 18 + 32  # 35 cells, odd
    back = cutline_stream.unpack(data, KEY)
    assert (back.npu, back.trained, back.rows, back.cols, back.model_id) == (
        True,
        False,
        7,
        5,
        0xA1B2C3D4,
    )
    assert back.codes() == codes and back.levels() == levels
    assert cutline_stream.datagram_length(40, 40) == 864


@pytest.mark.parametrize(
    "change, words",
    [
        ({"rows": 65}, "rows 65 is outside"),
        ({"rows": 50, "cols": 50, "codes": [0] * 2500, "levels": [0] * 2500}, "more than 2048"),
        ({"codes": [0] * 3}, "3 cells for a 2 x 2 grid"),
        ({"codes": [0, 0, 0, 3]}, "cell code 3"),
        ({"levels": [0, 0, 0, 4]}, "cell level 4"),
        ({"boot_id": 0}, "boot_id 0 is outside"),
        ({"model_id": 2**32}, "model_id"),
    ],
)
def test_pack_refuses_what_the_format_cannot_carry(change, words):
    args = {
        "boot_id": 1,
        "seq": 1,
        "frame_mono_ms": 1,
        "infer_ms": 1,
        "npu": True,
        "trained": True,
        "model_id": 1,
        "rows": 2,
        "cols": 2,
        "codes": [0, 1, 2, 0],
        "levels": [0, 1, 2, 3],
    } | change
    with pytest.raises(cutline_stream.WireError, match=words):
        cutline_stream.pack(KEY, **args)


def test_unpack_refuses_another_key_and_a_cut_datagram():
    data = cutline_stream.pack(
        KEY, boot_id=1, seq=1, frame_mono_ms=1, infer_ms=1, npu=True, trained=True,
        model_id=1, rows=2, cols=2, codes=[0, 1, 2, 0], levels=[0, 0, 0, 0],
    )  # fmt: skip
    with pytest.raises(cutline_stream.WireError, match="MAC"):
        cutline_stream.unpack(data, hashlib.sha256(b"other").digest())
    with pytest.raises(cutline_stream.WireError, match="bytes for 2 x 2"):
        cutline_stream.unpack(data[:-1], KEY)


# -- the sidecar and the classes --------------------------------------------------------------


def test_the_sidecar_maps_each_channel_to_its_wire_code_in_any_order():
    meta = parse_sidecar(SIDECAR | {"class_names": ["uncut", "not_grass", "cut"]})
    assert meta.codes == (1, 2, 0) and meta.tag == "pre_wide" and meta.trained is True


@pytest.mark.parametrize(
    "change, words",
    [
        ({"schema": "lawnberry-detector/1"}, "schema"),
        ({"class_names": ["cut", "uncut"]}, "must name cut, uncut and not_grass"),
        ({"class_names": ["cut", "cut", "not_grass"]}, "must name cut, uncut and not_grass"),
        ({"class_names": ["mowed", "uncut", "not_grass"]}, "must name cut, uncut and not_grass"),
        ({"trained": "yes"}, "trained must be"),
    ],
)
def test_a_sidecar_that_does_not_fit_is_refused(change, words):
    with pytest.raises(CutlineError, match=words):
        parse_sidecar(SIDECAR | change)


def test_a_missing_sidecar_says_so(tmp_path):
    with pytest.raises(CutlineError, match="does not exist"):
        read_sidecar(str(tmp_path / "cutline.json"))


def test_each_cell_takes_its_most_probable_class_and_a_confidence_level():
    # channels in the order uncut, cut, not_grass (wire codes 1, 0, 2); scale 1, zero point 0
    raw = np.array(
        [
            [[5, 0, 0], [0, 5, 0], [0, 0, 5]],  # sure: uncut, cut, not grass
            [[1, 0, 0], [0, 0, 0], [0, 2, 0]],  # unsure, a tie, middling
        ],
        dtype=np.uint8,
    )
    codes, levels = classify(raw, 1.0, 0, (1, 0, 2))
    assert codes.tolist() == [[1, 0, 2], [1, 1, 0]]  # a tie goes to the first channel
    assert levels[0].tolist() == [3, 3, 3]
    p_one = np.exp(1) / (np.exp(1) + 2)  # 0.576: below the first edge
    p_two = np.exp(2) / (np.exp(2) + 2)  # 0.787: two edges
    assert p_one < CONFIDENCE_EDGES[0] < CONFIDENCE_EDGES[1] < p_two < CONFIDENCE_EDGES[2]
    assert levels[1].tolist() == [0, 0, 2]


def test_the_input_is_the_pixels_themselves_at_the_exporters_calibration():
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    assert quantize(pixels, 1 / 255, 0) is pixels
    other = quantize(pixels, 2 / 255, 100)  # half the resolution, shifted
    assert other.dtype == np.uint8
    assert (int(other[0, 0, 0]), int(other[0, 2, 0]), int(other.max())) == (100, 101, 228)


# -- the model around a fake interpreter -------------------------------------------------------


class FakeInterpreter:
    def __init__(
        self,
        *,
        inp=(1, 320, 320, 3),
        out=(1, 40, 40, 3),
        in_dtype=np.uint8,
        out_dtype=np.uint8,
        in_quant=(1 / 255, 0),
        out_quant=(0.5, 0),
        outputs=1,
    ):
        self.inp, self.out, self.outputs = inp, out, outputs
        self.in_dtype, self.out_dtype = in_dtype, out_dtype
        self.in_quant, self.out_quant = in_quant, out_quant
        self.fed: np.ndarray | None = None
        self.result = np.zeros(out, dtype=out_dtype)

    def get_input_details(self):
        return [
            {
                "index": 0,
                "shape": np.array(self.inp),
                "dtype": self.in_dtype,
                "quantization": self.in_quant,
            }
        ]

    def get_output_details(self):
        return [
            {
                "index": 1 + k,
                "shape": np.array(self.out),
                "dtype": self.out_dtype,
                "quantization": self.out_quant,
            }
            for k in range(self.outputs)
        ]

    def set_tensor(self, index, value):
        assert index == 0
        self.fed = value

    def invoke(self):
        pass

    def get_tensor(self, index):
        assert index == 1
        return self.result


def model(**fake) -> tuple[CutlineModel, FakeInterpreter]:
    interpreter = FakeInterpreter(**fake)
    return CutlineModel.from_interpreter(interpreter, parse_sidecar(SIDECAR), npu=True), interpreter


@pytest.mark.parametrize(
    "fake, words",
    [
        ({"outputs": 2}, "2 outputs"),
        ({"inp": (1, 320, 320, 4)}, "not \\[1, H, W, 3\\]"),
        ({"out": (1, 40, 40, 2)}, "not \\[1, rows, cols, 3\\]"),
        ({"out": (1, 80, 80, 3)}, "does not fit one LBCL datagram"),
        ({"in_dtype": np.float32}, "the input is float32"),
        ({"in_dtype": np.int8}, "the input is int8: the NPU computes signed graphs wrongly"),
        ({"out_dtype": np.int8}, "the output is int8: the NPU computes signed graphs wrongly"),
        ({"out_quant": (0.0, 0)}, "carries no quantization"),
    ],
)
def test_a_graph_this_service_cannot_run_is_refused_when_it_loads(fake, words):
    with pytest.raises(CutlineError, match=words):
        model(**fake)


def test_a_frame_goes_in_as_its_pixels_and_comes_out_as_codes_and_levels():
    segmenter, interpreter = model()
    interpreter.result[0, :, :20, 0] = 20  # cut on the left half, sure
    interpreter.result[0, :, 20:, 1] = 20  # uncut on the right half, sure
    frame = Image.new("RGB", (320, 320), (10, 200, 30))
    segmentation, infer_ms = segmenter.infer(frame)
    assert interpreter.fed.shape == (1, 320, 320, 3) and interpreter.fed.dtype == np.uint8
    assert interpreter.fed[0, 0, 0].tolist() == [10, 200, 30]
    assert (segmentation.rows, segmentation.cols) == (40, 40) and infer_ms >= 0
    assert segmentation.shares() == {"cut": 0.5, "uncut": 0.5, "not_grass": 0.0}
    assert set(segmentation.levels.ravel().tolist()) == {3}
    assert segmentation.text_rows()[0] == "c" * 20 + "u" * 20


def test_a_frame_of_another_size_is_stretched_to_the_input():
    segmenter, interpreter = model()
    segmenter.infer(Image.new("RGB", (640, 480), (0, 0, 0)))
    assert interpreter.fed.shape == (1, 320, 320, 3)


def test_once_compares_the_npu_with_the_cpu_and_shows_a_delegate_that_computes_wrongly(
    monkeypatch, capsys, tmp_path
):
    """The Alta's delegate returned one class for every cell of a signed graph, with no error."""
    (tmp_path / "frame.jpg").write_bytes(jpeg())

    def load(path, *, delegate, teflon_library, cpu_threads):
        segmenter, interpreter = model()
        segmenter.npu = delegate == "teflon"
        interpreter.result[0, :, :, 1] = 20  # uncut everywhere
        if not segmenter.npu:
            interpreter.result[0, :, :10, 0] = 40  # the CPU says a quarter of it is cut
        return segmenter

    monkeypatch.setattr(alta_main, "CutlineModel", load)
    monkeypatch.setattr(alta_main, "_sha256", lambda path: SHA)
    config = tmp_path / "npu.json"
    config.write_text(json.dumps({"model": "", "cutline_model": "/m/cutline.tflite"}))
    args = ["--config", str(config), "--once", "--frame", str(tmp_path / "frame.jpg")]
    assert alta_main.main(args) == 0
    cut = json.loads(capsys.readouterr().out)["cutline"]
    assert cut["shares"]["uncut"] == 1.0 and cut["cpu_agreement"] == 0.75


# -- the service loop ---------------------------------------------------------------------------


class RecordingSender:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def send(self, datagram: bytes) -> None:
        self.sent.append(datagram)

    def close(self) -> None:
        pass


def jpeg(size=(320, 320)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (20, 160, 40)).save(out, format="JPEG", quality=90)
    return out.getvalue()


def test_the_loop_runs_the_segmenter_alone_and_sends_its_grid(monkeypatch):
    segmenter, interpreter = model()
    interpreter.result[0, :, :, 1] = 20  # all uncut, sure
    service = Service(
        Config(), None, [], key=KEY, key_problem=None, model_sha256=None,
        detector_problem="no detector is configured (model is empty)",
        cutline=segmenter, cutline_sha256=SHA,
    )  # fmt: skip
    assert service.sender is None and service.cut_sender is not None
    service.cut_sender = RecordingSender()
    monkeypatch.setattr(service_module.feed, "fetch", lambda url, timeout: feed.Frame(jpeg(), 4242))
    service.step()
    assert service.frames == 1 and service.last_frame_mono_ms == 4242 and service.cut_sent == 1
    back = cutline_stream.unpack(service.cut_sender.sent[0], KEY)
    assert (back.seq, back.frame_mono_ms, back.npu, back.trained) == (1, 4242, True, True)
    assert back.model_id == model_id(SHA) == 0xA1B2C3D4
    assert (back.rows, back.cols) == (40, 40) and set(back.codes()) == {1}
    status = service.status()
    assert status["model"] is None and status["detector_problem"].startswith("no detector")
    cut = status["cutline"]
    assert cut["loaded"] and cut["model_id"] == "a1b2c3d4" and cut["grid"] == [40, 40]
    assert (
        cut["shares"] == {"cut": 0.0, "uncut": 1.0, "not_grass": 0.0} and cut["stream"]["sent"] == 1
    )


def test_a_failing_segmenter_is_counted_and_the_frame_is_not(monkeypatch):
    segmenter, interpreter = model()

    def broken():
        raise RuntimeError("the NPU did not answer")

    interpreter.invoke = broken
    service = Service(
        Config(), None, [], key=None, key_problem="no key", model_sha256=None, cutline=segmenter
    )
    monkeypatch.setattr(service_module.feed, "fetch", lambda url, timeout: feed.Frame(jpeg(), 1))
    service.step()
    assert service.frames == 0 and service.cutline_failures == 1
    assert service.errors["cutline_infer"] == 1 and "did not answer" in service.last_error


def test_the_loop_needs_one_model_at_least():
    with pytest.raises(ValueError, match="neither"):
        Service(Config(), None, [], key=None, key_problem=None, model_sha256=None)


# -- configuration -------------------------------------------------------------------------------


def test_the_cut_line_defaults_are_its_model_and_the_next_port():
    cfg = Config()
    assert cfg.cutline_model == "/opt/lawnberry-npu/models/cutline.tflite"
    assert (cfg.port, cfg.cutline_port) == (47802, 47803)
    assert parse({"cutline_model": ""}).cutline_model == ""  # detector only
    assert parse({"model": ""}).model == ""  # cut line only


@pytest.mark.parametrize(
    "data, words",
    [
        ({"model": "", "cutline_model": ""}, "both empty"),
        ({"cutline_model": "models/cutline.tflite"}, "cutline_model must be an absolute path"),
        ({"cutline_port": 47802}, "cutline_port must differ from port"),
        ({"cutline_port": 70000}, "cutline_port must be a whole number"),
    ],
)
def test_a_bad_cut_line_setting_is_refused(data, words):
    with pytest.raises(ConfigError, match=words):
        parse(data)


def test_segmentation_shares_cover_the_grid():
    codes = np.array([[0, 1], [2, 2]], dtype=np.uint8)
    seg = Segmentation(codes, np.zeros_like(codes))
    assert seg.shares() == {"cut": 0.25, "uncut": 0.25, "not_grass": 0.5}
    assert seg.text_rows() == ["cu", "nn"]
