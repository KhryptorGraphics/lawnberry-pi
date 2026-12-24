"""Export a cut-line network to the uint8 TFLite graph the Alta's NPU runs, and prove it.

Run from the repo root in an env with torch and TensorFlow (on the Thor: thor-yardenv)::

    python -m workshop.export_cutline --checkpoint RUN/best.pt --calib-npy RUN/calib.npy \
        --out RUN/export
    python -m workshop.export_cutline --random wide --calib-dir DIR --out /tmp/cutline_smoke

``--random ARCH`` exports an untrained network: it proves the path, not a model.

The PyTorch network is rebuilt as a TensorFlow function from the same weights (no ONNX step), then
converted with full-integer, **per-tensor** quantization (Mesa 25.0.7 refuses per-axis). The
converter only writes int8, and Mesa 25.0.7's NPU delegate accepts an int8 graph and computes it
wrongly without an error (measured on the Alta, 2026-12-22), so ``to_uint8`` rewrites the graph
as uint8 with the same real values. The input is calibrated to exactly ``scale 1/255, zero point
0``: the Alta feeds the pixels as they are.

Writes into ``--out``: ``cutline.tflite``, its sidecar ``cutline.json`` (schema
``lawnberry-cutline/1``, read by ``alta_npu/cutline.py``) and ``export_report.json``. Writes no
model, and exits 1, when the graph holds an op or a quantization the NPU would not run
(``npu_problems``), or the graph disagrees with the float network beyond the tolerances. What the
NPU then computes is checked on the Alta: ``python3 -m alta_npu --once``, ``cpu_agreement``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SIDECAR_SCHEMA = "lawnberry-cutline/1"
MODEL_FILE = "cutline.tflite"
SIDECAR_FILE = "cutline.json"
# Rebuild tolerance: TensorFlow's float graph against PyTorch, in logit units.
MAX_REBUILD_DIFF = 1e-3
# The quantized graph's class per cell against the float network's, on the calibration frames.
MIN_ARGMAX_AGREEMENT = 0.95
NPU_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "ADD")


def tf_function(model, height: int, width: int):
    """The network as a TensorFlow function on ``1 x H x W x 3`` float input in 0..1 (NHWC)."""
    import tensorflow as tf

    weights = {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}

    def conv(x, name: str, stride: int, relu: bool):
        kernel = weights[f"{name}.weight"].transpose(2, 3, 1, 0)  # OIHW -> HWIO
        y = tf.nn.conv2d(x, tf.constant(kernel), strides=stride, padding="SAME")
        y = tf.nn.bias_add(y, tf.constant(weights[f"{name}.bias"]))
        return tf.nn.relu(y) if relu else y

    def depthwise(x, name: str):
        kernel = weights[f"{name}.weight"].transpose(2, 3, 0, 1)  # C1HW -> HWC1
        y = tf.nn.depthwise_conv2d(x, tf.constant(kernel), strides=[1, 1, 1, 1], padding="SAME")
        return tf.nn.relu(tf.nn.bias_add(y, tf.constant(weights[f"{name}.bias"])))

    @tf.function(input_signature=[tf.TensorSpec([1, height, width, 3], tf.float32, name="image")])
    def net(x):
        x = conv(x, "stem", 2, True)
        x = conv(x, "down1", 2, True)
        x = conv(x, "down2", 2, True)
        for i in range(model.blocks):
            x = x + conv(depthwise(x, f"dw.{i}"), f"pw.{i}", 1, True)
        return conv(x, "head", 1, False)

    return net


def representative(frames: np.ndarray):
    """Calibration inputs in 0..1, each holding one black and one white pixel.

    The two pixels pin the input range to exactly 0..1, so the converter picks scale 1/255 and
    zero point -128 (0 once unsigned); two pixels of a frame move no activation range that matters.
    """

    def gen():
        for frame in frames:
            x = frame.astype(np.float32)[np.newaxis] / 255.0
            x[0, 0, 0, :] = 0.0
            x[0, 0, 1, :] = 1.0
            yield [x]

    return gen


def to_uint8(model: bytes) -> bytes:
    """The per-tensor int8 graph as a uint8 graph of the same real values.

    Stored values and zero points both move up by 128, so ``scale * (q - zero_point)`` is
    unchanged for every tensor; the int32 biases stay. A per-axis tensor is refused: uint8
    kernels have none.
    """
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as fb

    root = fb.ModelT.InitFromPackedBuf(model, 0)
    moved: set[int] = set()  # buffers already shifted: two tensors may share one
    for graph in root.subgraphs:
        for tensor in graph.tensors:
            if tensor.type != fb.TensorType.INT8:
                continue
            quant = tensor.quantization
            if quant is None or quant.scale is None or len(quant.scale) != 1:
                raise ValueError(f"{tensor.name!r} is not per-tensor quantized")
            tensor.type = fb.TensorType.UINT8
            quant.zeroPoint = np.asarray(quant.zeroPoint, dtype=np.int64) + 128
            stored = root.buffers[tensor.buffer]
            if stored.data is not None and len(stored.data) and tensor.buffer not in moved:
                moved.add(tensor.buffer)
                stored.data = np.asarray(stored.data, dtype=np.uint8) ^ 0x80
    builder = flatbuffers.Builder(len(model))
    builder.Finish(root.Pack(builder), b"TFL3")
    return bytes(builder.Output())


def convert(net, frames: np.ndarray) -> bytes:
    """The network quantized on the calibration frames, as the uint8 graph the NPU computes."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [net.get_concrete_function()], tf.Module()
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative(frames)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter._experimental_disable_per_channel = True  # Mesa 25.0.7: per-axis is refused
    return to_uint8(converter.convert())


def npu_problems(model: bytes) -> list[str]:
    """Everything in the graph that Mesa 25.0.7's Teflon would not hand to the NPU, or gets wrong.

    The ops and the per-tensor rule are read from ``tfl_device.c:PrepareDelegate`` of the Alta's
    ``mesa-teflon-delegate`` 25.0.7. The uint8 rule is measured: that delegate takes signed
    graphs and computes every convolution and addition in them wrongly. An empty list is
    necessary, not sufficient: the Alta itself is the final check.
    """
    from tensorflow.lite.python import schema_py_generated as fb

    root = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(model, 0))
    op_names = {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith("_")}
    act_names = {v: k for k, v in vars(fb.ActivationFunctionType).items() if not k.startswith("_")}
    problems: list[str] = []
    if len(root.subgraphs) != 1:
        return [f"{len(root.subgraphs)} subgraphs, not one"]
    graph = root.subgraphs[0]

    def name(i: int) -> str:
        raw = graph.tensors[i].name
        return raw.decode() if isinstance(raw, bytes) else str(raw)

    def constant(i: int) -> bool:
        data = root.buffers[graph.tensors[i].buffer].data
        return data is not None and len(data) > 0

    def per_tensor(i: int) -> bool:
        quant = graph.tensors[i].quantization
        return (
            quant is not None
            and quant.scale is not None
            and len(quant.scale) == 1
            and quant.zeroPoint is not None
            and len(quant.zeroPoint) == 1
        )

    for i in list(graph.inputs) + list(graph.outputs):
        if graph.tensors[i].type != fb.TensorType.UINT8:
            problems.append(f"graph tensor {name(i)} is not uint8")
    signed = [name(i) for i, t in enumerate(graph.tensors) if t.type == fb.TensorType.INT8]
    if signed:
        problems.append(f"{len(signed)} int8 tensors (first {signed[0]}): computed wrongly")
    for k, op in enumerate(graph.operators):
        code = root.operatorCodes[op.opcodeIndex]
        kind = op_names.get(max(code.builtinCode, code.deprecatedBuiltinCode), "UNKNOWN")
        where = f"op {k} {kind}"
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            inputs = list(op.inputs)
            if len(inputs) < 3 or inputs[2] < 0:
                problems.append(f"{where}: no bias")
            for i in [*inputs[:3], *op.outputs]:
                if i >= 0 and not per_tensor(i):
                    problems.append(f"{where}: {name(i)} is not per-tensor quantized")
            options = op.builtinOptions
            activation = act_names.get(options.fusedActivationFunction, "?")
            if activation not in ("NONE", "RELU"):
                problems.append(f"{where}: fused activation {activation}")
            if options.dilationHFactor != 1 or options.dilationWFactor != 1:
                problems.append(f"{where}: dilation")
        elif kind == "ADD":
            if any(constant(i) for i in op.inputs):
                problems.append(f"{where}: a constant input")
            activation = act_names.get(op.builtinOptions.fusedActivationFunction, "?")
            if activation != "NONE":
                problems.append(f"{where}: fused activation {activation}")
        else:
            problems.append(f"{where}: not one of {', '.join(NPU_OPS)}")
    return problems


def run_tflite(model: bytes, frames: np.ndarray) -> tuple[np.ndarray, dict]:
    """Dequantized logits ``N x h x w x C`` of the graph, and its input/output quantization."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=model)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    logits = []
    for frame in frames:
        q = np.clip(np.round(frame.astype(np.float32) / 255.0 / in_scale) + in_zero, 0, 255)
        interpreter.set_tensor(inp["index"], q.astype(np.uint8)[np.newaxis])
        interpreter.invoke()
        raw = interpreter.get_tensor(out["index"])[0].astype(np.float32)
        logits.append((raw - out_zero) * out_scale)
    quant = {
        "input": {
            "scale": float(in_scale),
            "zero_point": int(in_zero),
            "shape": inp["shape"].tolist(),
        },
        "output": {
            "scale": float(out_scale),
            "zero_point": int(out_zero),
            "shape": out["shape"].tolist(),
        },
    }
    return np.stack(logits), quant


def compare(model, net, tflite: bytes, frames: np.ndarray) -> dict:
    """PyTorch against the TensorFlow rebuild (float), and against the quantized graph."""
    import torch

    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255.0)
        reference = model(x).permute(0, 2, 3, 1).numpy()
    rebuilt = np.concatenate(
        [net(frame.astype(np.float32)[np.newaxis] / 255.0).numpy() for frame in frames]
    )
    quantized, quant = run_tflite(tflite, frames)
    agree = float((quantized.argmax(-1) == reference.argmax(-1)).mean())
    return {
        "frames": int(len(frames)),
        "rebuild_max_abs_diff": float(np.abs(rebuilt - reference).max()),
        "quantized_argmax_agreement": round(agree, 4),
        "quantized_mean_abs_error": float(np.abs(quantized - reference).mean()),
        "float_logit_std": float(reference.std()),
        "quantization": quant,
    }


def load_frames(args: argparse.Namespace, size: int) -> np.ndarray:
    """Calibration frames, ``N x size x size x 3`` uint8, as the Alta receives them."""
    if args.calib_npy:
        frames = np.load(args.calib_npy)
        if frames.ndim != 4 or frames.shape[1:] != (size, size, 3) or frames.dtype != np.uint8:
            raise SystemExit(
                f"{args.calib_npy}: {frames.shape} {frames.dtype}, "
                f"not N x {size} x {size} x 3 uint8"
            )
        return frames[: args.calib_count]
    from PIL import Image

    from .cutline_data import npu_pixels

    paths = sorted(
        p for p in Path(args.calib_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not paths:
        raise SystemExit(f"{args.calib_dir}: no .jpg/.jpeg/.png images")
    rng = np.random.default_rng(0)
    picked = [
        paths[i]
        for i in sorted(rng.choice(len(paths), min(args.calib_count, len(paths)), replace=False))
    ]
    frames = []
    for path in picked:
        with Image.open(path) as image:
            frames.append(npu_pixels(image, size))
    return np.stack(frames)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="workshop.export_cutline", description=__doc__.splitlines()[0]
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="best.pt written by workshop.train_cutline")
    source.add_argument(
        "--random", metavar="ARCH", help="an untrained network: proves the path only"
    )
    calib = parser.add_mutually_exclusive_group(required=True)
    calib.add_argument(
        "--calib-npy", help="N x S x S x 3 uint8 frames (the trainer writes calib.npy)"
    )
    calib.add_argument("--calib-dir", help="images, any size; put through the /npu-frame transform")
    parser.add_argument("--calib-count", type=int, default=200)
    parser.add_argument("--size", type=int, default=320, help="the square input (/npu-frame?size=)")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--tag", default=None, help="recorded in the sidecar; default: the out dir name"
    )
    parser.add_argument("--min-agreement", type=float, default=None)
    args = parser.parse_args(argv)

    import torch

    from .cutline_model import CLASS_NAMES, STRIDE, build, load_checkpoint

    torch.manual_seed(0)
    model = load_checkpoint(args.checkpoint) if args.checkpoint else build(args.random).eval()
    frames = load_frames(args, args.size)
    net = tf_function(model, args.size, args.size)
    tflite = convert(net, frames)
    problems = npu_problems(tflite)
    report = compare(model, net, tflite, frames)
    min_agreement = (
        args.min_agreement
        if args.min_agreement is not None
        else (0.0 if args.random else MIN_ARGMAX_AGREEMENT)
    )
    quant_in = report["quantization"]["input"]
    if quant_in["zero_point"] != 0 or abs(quant_in["scale"] * 255.0 - 1.0) > 1e-3:
        problems.append(f"input quantization {quant_in}, not scale 1/255 zero point 0")
    if report["rebuild_max_abs_diff"] > MAX_REBUILD_DIFF:
        problems.append(f"the TensorFlow rebuild differs by {report['rebuild_max_abs_diff']:.2e}")
    if report["quantized_argmax_agreement"] < min_agreement:
        problems.append(
            f"quantized argmax agreement {report['quantized_argmax_agreement']} < {min_agreement}"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = [args.size // STRIDE, args.size // STRIDE]
    report.update(
        {
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": args.checkpoint or f"random:{args.random}",
            "arch": model.arch,
            "params": int(sum(p.numel() for p in model.parameters())),
            "npu_problems": problems,
            "tflite_bytes": len(tflite),
            "tflite_sha256": sha256(tflite),
        }
    )
    (out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if problems:
        print("export refused:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    (out / MODEL_FILE).write_bytes(tflite)
    sidecar = {
        "schema": SIDECAR_SCHEMA,
        "tag": args.tag or out.name,
        "arch": model.arch,
        "class_names": list(CLASS_NAMES[: model.classes]),
        "input": [args.size, args.size],
        "grid": grid,
        "input_quantization": {"scale": quant_in["scale"], "zero_point": quant_in["zero_point"]},
        "per_tensor": True,
        "trained": not args.random,
        "source": report["source"],
        "tflite_sha256": report["tflite_sha256"],
        "created_utc": report["created_utc"],
    }
    (out / SIDECAR_FILE).write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "arch",
                    "params",
                    "tflite_bytes",
                    "rebuild_max_abs_diff",
                    "quantized_argmax_agreement",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
