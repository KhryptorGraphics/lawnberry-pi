"""The sidecar of a detector's ONNX export, for the host that carries no backend.

The format and its refusals are the Pi's (``backend/src/drivers/ai/yolo26.py``,
``load_spec_file``); a test holds the two readers to the same answers. An ONNX model's sidecar
names its file by ``onnx_sha256``: the limits and the ``logit_offset`` of a HEF's sidecar were
measured on the HEF and are not taken for the ONNX. ``middle_look`` is checked and has no effect:
the eyes this host gets are no larger than the model's input.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "lawnberry-detector/1"
#: A sidecar with a ``logit_offset``, and one with ``class_conf_thresholds``.
SCHEMA_OFFSET = "lawnberry-detector/2"
SCHEMA_CLASS_CONF = "lawnberry-detector/3"
SCHEMA_MIDDLE_LOOK = "lawnberry-detector/4"
MAX_LOGIT_OFFSET = 3.0


@dataclass(frozen=True)
class Sidecar:
    class_names: tuple[str, ...]
    input_size: int
    conf_threshold: float
    max_det: int
    logit_offset: float
    #: Confidence limits of single classes, by name; every other class has ``conf_threshold``.
    class_limits: Mapping[str, float]
    tag: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_sidecar(path: str | Path, model: str | Path) -> Sidecar:
    """``path`` as the sidecar of the ONNX file ``model``; ValueError or OSError saying what is
    wrong with it."""
    path, model = Path(path), Path(model)
    raw = json.loads(path.read_text(encoding="utf-8"))

    def bad(why: str) -> ValueError:
        return ValueError(f"{path.name}: {why}")

    if not isinstance(raw, dict):
        raise bad("the sidecar must be a JSON object")
    schema = raw.get("schema")
    if schema not in (SCHEMA, SCHEMA_OFFSET, SCHEMA_CLASS_CONF, SCHEMA_MIDDLE_LOOK):
        raise bad(f"schema {schema!r} is not a detector sidecar's")
    if raw.get("arch") != "yolo26":
        raise bad(f"unsupported arch {raw.get('arch')!r}")
    input_size = raw.get("input_size")
    if not _is_count(input_size):
        raise bad("input_size must be a positive int")
    names = raw.get("class_names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise bad("class_names must be a non-empty list of str")
    conf = raw.get("conf_threshold", 0.25)
    if not _is_number(conf) or not 0.0 < conf < 1.0:
        raise bad("conf_threshold must be in (0, 1)")
    max_det = raw.get("max_det", 100)
    if not _is_count(max_det):
        raise bad("max_det must be a positive int")
    offset = raw.get("logit_offset", None if schema == SCHEMA_OFFSET else 0.0)
    if not _is_number(offset) or not -MAX_LOGIT_OFFSET <= offset <= MAX_LOGIT_OFFSET:
        raise bad(f"logit_offset must be within +-{MAX_LOGIT_OFFSET}")
    if offset and schema == SCHEMA:
        raise bad(f"a logit_offset needs schema {SCHEMA_OFFSET!r}")
    if "class_conf_thresholds" in raw and schema in (SCHEMA, SCHEMA_OFFSET):
        raise bad(f"class_conf_thresholds needs schema {SCHEMA_CLASS_CONF!r}")
    if not isinstance(raw.get("middle_look", False), bool):
        raise bad("middle_look must be true or false")
    if "middle_look" in raw and schema != SCHEMA_MIDDLE_LOOK:
        raise bad(f"middle_look needs schema {SCHEMA_MIDDLE_LOOK!r}")
    limits = raw.get("class_conf_thresholds", {})
    if not isinstance(limits, dict):
        raise bad("class_conf_thresholds must be an object of class name to limit")
    unknown = sorted(set(limits) - set(names))
    if unknown:
        raise bad(f"class_conf_thresholds names classes the model lacks: {', '.join(unknown)}")
    for name, value in limits.items():
        if not _is_number(value) or not 0.0 < value < 1.0:
            raise bad(f"class_conf_thresholds[{name!r}] must be in (0, 1)")
    if raw.get("onnx_sha256") != _sha256(model):
        if "onnx_sha256" not in raw and "hef_sha256" in raw:
            raise bad(f"it is a HEF's sidecar (hef_sha256), not the sidecar of {model.name}")
        raise bad(f"it is not the sidecar of {model.name} (onnx_sha256 does not match)")
    return Sidecar(
        class_names=tuple(names),
        input_size=input_size,
        conf_threshold=float(conf),
        max_det=max_det,
        logit_offset=float(offset),
        class_limits={name: float(value) for name, value in limits.items()},
        tag=str(raw.get("tag") or path.stem),
    )


__all__ = [
    "MAX_LOGIT_OFFSET",
    "SCHEMA",
    "SCHEMA_CLASS_CONF",
    "SCHEMA_MIDDLE_LOOK",
    "SCHEMA_OFFSET",
    "Sidecar",
    "load_sidecar",
]
