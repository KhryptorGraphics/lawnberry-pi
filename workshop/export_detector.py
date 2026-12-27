"""W5 detector export for Hailo: end2end ONNX, HEF sidecar spec, CPU reference boxes.

Run from the repo root with the Python of the training environment
(``"$(python3 -m gpu_host env training)/bin/python"``); no graphics card is needed. ``tflite`` is
the model for the Alta (``docs/alta-npu-detections.md``):

    python -m workshop.export_detector onnx --tag smoke [--device cpu]
    python -m workshop.export_detector check --onnx best.onnx
    python -m workshop.export_detector net --onnx best.onnx          # yolo26s, yolo26m, ...
    python -m workshop.export_detector spec --names-from best.onnx --hef x.hef --tag T \
        [--calib DIR] --out x.json
    python -m workshop.export_detector spec --names-from best.onnx --tag T --out best.json
    python -m workshop.export_detector class-limits --sidecar x.json --limits LIMITS.json
    python -m workshop.export_detector reference --weights yolo26s.pt --image bus.jpg \
        [--conf 0.5] --out ref.json
    python -m workshop.export_detector tflite --tag yard1 [--imgsz 640]

The Hailo model zoo v2.19.1 ``yolo26`` config parses the ONNX up to the six
``one2one`` head convolutions, which exist only in an ``end2end=True`` export.
The sidecar spec (schema ``lawnberry-detector/1``) is what
``backend/src/drivers/ai/yolo26.py`` loads next to the HEF on the Pi. Without ``--hef`` it is
the sidecar of the ONNX itself (``onnx_sha256``), which the Thor's detector runs.
``class-limits`` gives single classes their own confidence limit in it, from the file that
``scripts/eval_detector.py --class-limits`` wrote while scoring that HEF (schema
``lawnberry-detector/3``). A sidecar that asks for a second look at the middle of every picture
(``"middle_look": true``, schema ``lawnberry-detector/4``) is written by hand and keeps its schema.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from gpu_host.install import InstallError, find_uv
from gpu_host.tracks import data_dir

SPEC_SCHEMA = "lawnberry-detector/1"
DFC_VERSION = "3.34.0"
MODEL_ZOO_VERSION = "2.19.1"

# Zoo v2.19.1 cfg/base/yolo26.yaml parser end nodes: box heads (stride 8/16/32),
# then class heads (stride 8/16/32).
YOLO26_END_NODES: tuple[str, ...] = tuple(
    f"/model.23/one2one_{head}.{i}/one2one_{head}.{i}.2/Conv"
    for head in ("cv2", "cv3")
    for i in range(3)
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing_end_nodes(onnx_path: Path) -> list[str]:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    present = {n.name for n in model.graph.node}
    return [n for n in YOLO26_END_NODES if n not in present]


def check_end_nodes(onnx_path: Path) -> None:
    missing = missing_end_nodes(onnx_path)
    if missing:
        raise SystemExit(f"missing yolo26 end nodes: {', '.join(missing)}")


def zoo_network(onnx_path: Path) -> str:
    """The model zoo network of an export (``yolo26s``, ``yolo26m``, ...), from its metadata.

    The size decides which layers the zoo's model script puts in 16 bits, and nothing else says
    it: the trainer names every run directory ``yolo26s_<tag>``, whatever size it trained.
    """
    import onnx

    props = onnx.load(str(onnx_path), load_external_data=False).metadata_props
    description = next((p.value for p in props if p.key == "description"), "")
    found = re.search(r"\bYOLO(26[nsmlx])\b", description, re.IGNORECASE)
    if not found:
        raise SystemExit(f"{onnx_path}: its metadata names no YOLO26 size: {description!r}")
    return f"yolo{found[1].lower()}"


def export_hailo_onnx(best_pt: Path, device: str, imgsz: int = 640) -> Path:
    """Export ``best_pt`` as an end2end ONNX the zoo yolo26 parser accepts, beside it."""
    import onnx
    from ultralytics import YOLO

    onnx_path = Path(
        YOLO(str(best_pt)).export(
            format="onnx", opset=17, simplify=True, end2end=True, device=device, imgsz=imgsz
        )
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)), full_check=False)
    check_end_nodes(onnx_path)
    return onnx_path


def class_names_from(path: Path) -> list[str]:
    """Class names in index order from ONNX metadata ``names`` or ``YOLO(pt).names``."""
    if path.suffix == ".onnx":
        import onnx

        props = onnx.load(str(path), load_external_data=False).metadata_props
        meta = {p.key: p.value for p in props}
        if "names" not in meta:
            raise SystemExit(f"{path}: no 'names' in ONNX metadata")
        names = ast.literal_eval(meta["names"])
    else:
        from ultralytics import YOLO

        names = YOLO(str(path)).names
    if isinstance(names, dict):
        keys = sorted(int(k) for k in names)
        if keys != list(range(len(keys))):
            raise SystemExit(f"{path}: class ids are not contiguous: {keys}")
        return [str(names[k]) for k in keys]
    return [str(n) for n in names]


def build_spec(
    names_from: Path,
    hef: Path | None,
    tag: str,
    calib: Path | None,
    model_script: str | None = None,
) -> dict:
    """The sidecar of ``hef``, or without one of the ONNX ``names_from`` itself."""
    if hef is None and names_from.suffix != ".onnx":
        raise SystemExit("without --hef the sidecar is the ONNX's: --names-from must be an .onnx")
    spec = {
        "schema": SPEC_SCHEMA,
        "arch": "yolo26",
        "input_size": 640,
        "class_names": class_names_from(names_from),
        "conf_threshold": 0.25,
        "max_det": 100,
        "tag": tag,
    }
    if hef is None:
        spec["onnx_sha256"] = sha256_of(names_from)
    else:
        spec |= {
            "hef_sha256": sha256_of(hef),
            "names_source": str(names_from),
            "names_source_sha256": sha256_of(names_from),
            "dfc_version": DFC_VERSION,
            "model_zoo_version": MODEL_ZOO_VERSION,
            "calibration_dir": str(calib) if calib else None,
            "model_script": model_script,
        }
    spec["created_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    return spec


def add_class_limits(sidecar: dict, limits: dict) -> dict:
    """``sidecar`` with the per-class confidence limits of ``limits`` (a ``--class-limits`` file
    of ``eval_detector.py``), refused unless they were measured on the sidecar's HEF, with the
    confidence correction and the looks the sidecar gives it."""
    from backend.src.drivers.ai.yolo26 import (
        SPEC_SCHEMA_CLASS_CONF,
        SPEC_SCHEMA_MIDDLE_LOOK,
        check_class_conf,
    )

    table = limits.get("class_conf_thresholds")
    if not table:
        raise SystemExit("the limits file holds no class limit")
    if not sidecar.get("hef_sha256") or limits.get("model_sha256") != sidecar["hef_sha256"]:
        raise SystemExit("the limits were not measured on this sidecar's HEF")
    if limits.get("logit_offset") != sidecar.get("logit_offset", 0.0):
        raise SystemExit(
            f"the limits were measured with logit_offset {limits.get('logit_offset')}, the "
            f"sidecar has {sidecar.get('logit_offset', 0.0)}: score again with the sidecar"
        )
    if limits.get("middle_look", False) != sidecar.get("middle_look", False):
        raise SystemExit(
            "the limits were measured with another middle_look than the sidecar's: score again "
            "with the sidecar"
        )
    try:
        table = check_class_conf(table, sidecar.get("class_names", []))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    schema = SPEC_SCHEMA_MIDDLE_LOOK if "middle_look" in sidecar else SPEC_SCHEMA_CLASS_CONF
    return {**sidecar, "schema": schema, "class_conf_thresholds": table}


def reference_detections(weights: Path, image: Path, conf: float) -> list[dict]:
    from ultralytics import YOLO

    res = YOLO(str(weights)).predict(str(image), conf=conf, device="cpu", verbose=False)[0]
    names = res.names
    dets = []
    for xyxy, c, s in zip(
        res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True
    ):
        dets.append(
            {
                "class": str(names[int(c)]),
                "class_id": int(c),
                "confidence": float(s),
                "bbox": [float(v) for v in xyxy],
            }
        )
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets


#: The six head tensors, named by the two convolutions a YOLO26 export ends at.
TFLITE_HEAD_MARKERS = ("one2one_cv2", "one2one_cv3")


def missing_tflite_heads(details: list[dict], input_size: int = 640) -> list[str]:
    """Which of the six head tensors a TFLite export is missing (empty when complete).

    The check is geometric, not by name: ``group_outputs`` proves that the interpreter exposes
    three ``(H, W, 4)`` box tensors and three ``(H, W, nc)`` class tensors at strides 8, 16 and
    32, which is what the shared decoder needs. Exporter names vary (``one2one_cv2_0``,
    ``StatefulPartitionedCall:1``), so a name is required only to carry ``one2one`` - the
    marker that says this is the head and not some other six-output model.
    """
    from yard_perception.yolo26 import ModelError, group_outputs

    try:
        group_outputs(details, input_size=input_size)
    except ModelError as exc:
        return [str(exc)]
    named = [str(detail.get("name") or "") for detail in details]
    if not any(marker in name for name in named for marker in TFLITE_HEAD_MARKERS):
        return [f"no output name carries one of {', '.join(TFLITE_HEAD_MARKERS)}: {named}"]
    return []


def tflite_details(path: Path) -> list[dict]:
    """``[{"name", "shape"}]`` of a ``.tflite`` model's outputs (TensorFlow, lazily imported)."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
    return [
        {"name": detail["name"], "shape": list(detail["shape"])}
        for detail in interpreter.get_output_details()
    ]


#: Turns an ONNX into TFLite on either GPU machine. uv keeps it in an environment of its own: the
#: packages it pins are not the training environment's.
ONNX2TF = "onnx2tf==2.6.9"
#: How far a value of the TFLite's head tensors may be from the ONNX's, which reach about 170.
TFLITE_TOLERANCE = 0.01


def cut_at_heads(onnx_path: Path, out: Path) -> None:
    """The network up to the six head convolutions; what follows them is the decoder's work."""
    import onnx
    from onnx.utils import Extractor

    model = onnx.load(str(onnx_path))
    outputs = {node.name: node.output[0] for node in model.graph.node}
    heads = [outputs[name] for name in YOLO26_END_NODES]
    onnx.save(Extractor(model).extract_model([model.graph.input[0].name], heads), str(out))


def largest_difference(heads: Path, model: Path) -> float:
    """Between the six head tensors of the ONNX and of the TFLite, for one picture of noise."""
    import numpy as np
    import onnxruntime
    import tensorflow as tf

    from yard_perception.yolo26 import STRIDES, group_outputs

    session = onnxruntime.InferenceSession(str(heads), providers=["CPUExecutionProvider"])
    entry = session.get_inputs()[0]
    picture = np.random.default_rng(0).random(entry.shape, dtype=np.float32)
    expected = session.run(None, {entry.name: picture})  # in the order of YOLO26_END_NODES
    interpreter = tf.lite.Interpreter(model_path=str(model))
    interpreter.allocate_tensors()
    interpreter.set_tensor(
        interpreter.get_input_details()[0]["index"], picture.transpose(0, 2, 3, 1)
    )
    interpreter.invoke()
    roles = group_outputs(interpreter.get_output_details(), input_size=entry.shape[2])
    order = [f"{kind}{stride}" for kind in ("box", "cls") for stride in STRIDES]
    return max(
        float(np.abs(interpreter.get_tensor(roles[role]) - want.transpose(0, 2, 3, 1)).max())
        for role, want in zip(order, expected, strict=True)
    )


def export_tflite(best_pt: Path, imgsz: int) -> Path:
    """``best_pt`` as a TFLite model that ends at the six head tensors, beside it.

    Ultralytics' own export has one finished output instead, and refuses the Thor. So the ONNX is
    cut at the heads and converted. Nothing is written unless its numbers are the ONNX's.
    """
    target = best_pt.with_name(f"{best_pt.stem}_{imgsz}.tflite")
    with tempfile.TemporaryDirectory() as folder:
        # From a copy: the ONNX lands beside its weights, where the run keeps the one in use.
        weights = Path(shutil.copy(best_pt, folder))
        heads = Path(folder) / "heads.onnx"
        cut_at_heads(export_hailo_onnx(weights, "cpu", imgsz), heads)
        print(f"converting with {ONNX2TF}; the first time uv fetches it, which takes minutes")
        tool = [find_uv(), "tool", "run", "--python", "3.12", "--from", ONNX2TF, "onnx2tf"]
        done = subprocess.run(
            [*tool, "-i", str(heads), "-o", folder], capture_output=True, text=True, check=False
        )
        model = Path(folder) / "heads_float32.tflite"
        if done.returncode or not model.is_file():
            raise SystemExit(f"{ONNX2TF} made no model:\n{(done.stderr or done.stdout)[-3000:]}")
        if missing := missing_tflite_heads(tflite_details(model), imgsz):
            raise SystemExit(f"the TFLite is not a yard detector: {missing[0]}")
        if (off := largest_difference(heads, model)) > TFLITE_TOLERANCE:
            raise SystemExit(f"the TFLite's numbers are not the ONNX's: up to {off:.3g} apart")
        shutil.copy(model, target)
    return target


def _run_dir(tag: str) -> Path:
    """The trainer's folder of ``tag`` (named ``yolo26s_`` whatever the size), with its weights."""
    run_dir = data_dir() / "models" / f"yolo26s_{tag}"
    _require_weights(run_dir / "weights" / "best.pt")
    return run_dir


def cmd_tflite(a) -> int:
    best = _run_dir(a.tag) / "weights" / "best.pt"
    try:
        model = export_tflite(best, a.imgsz)
    except InstallError as exc:
        raise SystemExit(str(exc)) from exc
    names = model.with_name("yard_classes.txt")
    names.write_text("\n".join(class_names_from(best)) + "\n", encoding="utf-8")
    print(f"TFLite with the six YOLO26 head tensors: {model}\nits classes: {names}")
    return 0


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _require_weights(best: Path) -> None:
    """Fail with a usable message when the weights are not in the data folder.

    An unmounted data root makes ``exists()`` itself raise ``OSError: [Errno 19] No device``,
    which is otherwise a traceback from inside pathlib.
    """
    try:
        present = best.exists()
    except OSError as exc:
        raise SystemExit(
            f"cannot read {best.parent} ({exc}): set LB to the folder that holds data/models"
        ) from exc
    if not present:
        raise SystemExit(f"no weights: {best}")


def cmd_onnx(a) -> int:
    run_dir = _run_dir(a.tag)
    onnx_path = export_hailo_onnx(run_dir / "weights" / "best.pt", a.device)
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({"onnx": str(onnx_path), "onnx_opset": 17, "onnx_end2end": True})
    _write_json(manifest_path, manifest)
    print(f"end2end ONNX with yolo26 end nodes: {onnx_path}")
    return 0


def cmd_check(a) -> int:
    missing = missing_end_nodes(Path(a.onnx))
    if missing:
        print("missing yolo26 end nodes:", *missing, sep="\n  ", file=sys.stderr)
        return 1
    print(f"ok: all {len(YOLO26_END_NODES)} yolo26 end nodes present in {a.onnx}")
    return 0


def cmd_net(a) -> int:
    print(zoo_network(Path(a.onnx)))
    return 0


def cmd_spec(a) -> int:
    calib = Path(a.calib) if a.calib else None
    hef = Path(a.hef) if a.hef else None
    spec = build_spec(Path(a.names_from), hef, a.tag, calib, a.model_script)
    _write_json(Path(a.out), spec)
    print(f"spec ({len(spec['class_names'])} classes, tag {a.tag}): {a.out}")
    return 0


def cmd_class_limits(a) -> int:
    path = Path(a.sidecar)
    spec = add_class_limits(
        json.loads(path.read_text(encoding="utf-8")),
        json.loads(Path(a.limits).read_text(encoding="utf-8")),
    )
    _write_json(path, spec)
    print(f"{len(spec['class_conf_thresholds'])} class limits in {path}")
    return 0


def cmd_reference(a) -> int:
    dets = reference_detections(Path(a.weights), Path(a.image), a.conf)
    _write_json(Path(a.out), dets)
    print(f"{len(dets)} reference detections: {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YOLO26 export for Hailo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("onnx", help="re-export a run's best.pt as end2end ONNX")
    p.add_argument("--tag", required=True)
    p.add_argument("--device", default="cpu")
    p.set_defaults(fn=cmd_onnx)

    p = sub.add_parser("check", help="verify the six yolo26 end nodes")
    p.add_argument("--onnx", required=True)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("net", help="print the model zoo network of an export (yolo26s, yolo26m)")
    p.add_argument("--onnx", required=True)
    p.set_defaults(fn=cmd_net)

    p = sub.add_parser("spec", help="write the sidecar spec of a HEF, or of an ONNX")
    p.add_argument("--names-from", required=True)
    p.add_argument("--hef", help="without it: the sidecar of the --names-from ONNX")
    p.add_argument("--tag", required=True)
    p.add_argument("--calib")
    p.add_argument("--model-script", help="alls used for the compile (zoo default or derived)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_spec)

    p = sub.add_parser("class-limits", help="put measured per-class limits into a sidecar")
    p.add_argument("--sidecar", required=True)
    p.add_argument("--limits", required=True, help="eval_detector.py --class-limits output")
    p.set_defaults(fn=cmd_class_limits)

    p = sub.add_parser("reference", help="CPU reference detections for one image")
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_reference)

    p = sub.add_parser("tflite", help="the model for the Alta, which ends at the six head tensors")
    p.add_argument("--tag", required=True)
    p.add_argument("--imgsz", type=int, default=640, help="the side of its input, in pixels")
    p.set_defaults(fn=cmd_tflite)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
