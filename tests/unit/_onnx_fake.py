"""ONNX Runtime as far as the Thor's detector uses it, and a model file with its sidecar."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def onnxruntime(
    rows: list[list[float]],
    *,
    names: list[str] | None = None,
    output_shape: tuple = (1, 1000, 6),
    seen: list | None = None,
) -> SimpleNamespace:
    """A stand-in module whose sessions answer ``rows`` ``(N, 6)``; ``seen`` gets each input."""

    class SessionOptions:
        def add_session_config_entry(self, key, value):
            pass

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None):
            pass

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)", shape=[1, 3, 640, 640])]

        def get_outputs(self):
            return [SimpleNamespace(name="output0", shape=list(output_shape))]

        def get_modelmeta(self):
            meta = {} if names is None else {"names": str(dict(enumerate(names)))}
            return SimpleNamespace(custom_metadata_map=meta)

        def run(self, outputs, feed):
            if seen is not None:
                seen.append(feed["images"])
            return [np.array(rows, dtype=np.float32).reshape(-1, 6)[None]]

    return SimpleNamespace(SessionOptions=SessionOptions, InferenceSession=InferenceSession)


def write_model(folder: Path, names: list[str], **sidecar) -> Path:
    """``yard.onnx`` (stand-in bytes) with ``yard.json``, the sidecar of those bytes."""
    model = folder / "yard.onnx"
    model.write_bytes(b"stand-in ONNX bytes")
    document = {
        "schema": "lawnberry-detector/1",
        "arch": "yolo26",
        "input_size": 640,
        "class_names": names,
        "onnx_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        **sidecar,
    }
    (folder / "yard.json").write_text(json.dumps(document), encoding="utf-8")
    return model
