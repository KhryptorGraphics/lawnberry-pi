"""The cut-line exporter keeps the graph on the Alta's NPU, and its check is not vacuous.

Needs torch and TensorFlow (on the Thor: thor-yardenv); skipped where either is missing.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("tensorflow")

from workshop.cutline_model import build, same_pads  # noqa: E402
from workshop.export_cutline import (  # noqa: E402
    compare,
    convert,
    npu_problems,
    tf_function,
    to_uint8,
)

SIZE = 64  # a small square input: the graph and its checks do not depend on the size


@pytest.fixture(scope="module")
def frames() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (8, SIZE, SIZE, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    "size, kernel, stride, pads",
    [(320, 3, 2, (0, 1)), (7, 3, 2, (1, 1)), (40, 3, 1, (1, 1)), (40, 1, 1, (0, 0))],
)
def test_same_padding_is_tensorflows(size, kernel, stride, pads):
    assert same_pads(size, kernel, stride) == pads


@pytest.mark.parametrize("arch", ["bandnet", "wide"])
def test_an_export_is_all_npu_ops_and_matches_the_float_network(arch, frames):
    torch.manual_seed(0)
    model = build(arch).eval()
    net = tf_function(model, SIZE, SIZE)
    tflite = convert(net, frames)
    assert npu_problems(tflite) == []
    report = compare(model, net, tflite, frames)
    assert report["rebuild_max_abs_diff"] < 1e-4
    assert report["quantization"]["input"]["zero_point"] == 0
    assert report["quantization"]["input"]["scale"] * 255 == pytest.approx(1.0, abs=1e-3)
    assert report["quantization"]["output"]["shape"] == [1, SIZE // 8, SIZE // 8, 3]


def int8_graph(frames, *, per_channel: bool) -> bytes:
    """What TensorFlow's converter writes by itself: signed tensors."""
    model = build("bandnet").eval()
    net = tf_function(model, SIZE, SIZE)
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [net.get_concrete_function()], tf.Module()
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: (
        [f[np.newaxis].astype(np.float32) / 255] for f in frames
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter._experimental_disable_per_channel = not per_channel
    return converter.convert()


def outputs(model: bytes, frames) -> np.ndarray:
    """The graph's real-valued output for each frame, whatever its number format."""
    interpreter = tf.lite.Interpreter(model_content=model)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    logits = []
    for frame in frames:
        q = frame.astype(int) + inp["quantization"][1]  # scale 1/255 in both
        interpreter.set_tensor(inp["index"], q.astype(inp["dtype"])[np.newaxis])
        interpreter.invoke()
        scale, zero = out["quantization"]
        logits.append((interpreter.get_tensor(out["index"])[0].astype(float) - zero) * scale)
    return np.stack(logits)


def test_a_per_channel_graph_is_named_as_one_the_npu_refuses(frames):
    """The default converter quantizes conv weights per channel: Mesa 25.0.7 refuses that."""
    signed = int8_graph(frames, per_channel=True)
    assert any("not per-tensor quantized" in p for p in npu_problems(signed))
    with pytest.raises(ValueError, match="not per-tensor"):
        to_uint8(signed)


def test_a_signed_graph_is_refused_and_its_unsigned_form_computes_the_same(frames):
    """The Alta's NPU takes an int8 graph and returns wrong classes: only uint8 may leave here."""
    signed = int8_graph(frames, per_channel=False)
    assert any("int8 tensors" in p and "wrongly" in p for p in npu_problems(signed))
    unsigned = to_uint8(signed)
    assert npu_problems(unsigned) == []
    a, b = outputs(signed, frames), outputs(unsigned, frames)
    step = tf.lite.Interpreter(model_content=signed).get_output_details()[0]["quantization"][0]
    assert a.std() > step  # the outputs vary, so agreeing means something
    assert np.abs(a - b).max() <= 2 * step + 1e-6  # the two kernels may round differently
