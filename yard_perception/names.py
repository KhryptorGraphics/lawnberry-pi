"""Which names a model's class ids index, on the hosts that run the detector as TFLite.

A detection must never get a name from a list that does not belong to the model that made it.
The model's own names come first; a labels file is used only when it can be the model's.
"""

from __future__ import annotations

import ast
import json
import os
import zipfile
from collections.abc import Mapping, Sequence

from .classes import COCO_NAMES, NAMES

#: A list that starts like the yard's is taken for it from this length (the first version's).
_YARD_MIN = 24


def embedded_names(model_path: str | os.PathLike[str]) -> list[str] | None:
    """The class names the model file carries, in id order; None when it carries none.

    Ultralytics appends a zip holding ``metadata.json`` to the ``.tflite`` it exports.
    """
    try:
        with zipfile.ZipFile(model_path) as archive:
            names = json.loads(archive.read("metadata.json"))["names"]
        if isinstance(names, dict):
            names = [names[str(i)] for i in range(len(names))]
        return [str(name) for name in names]
    except Exception:  # an optional part of the file: without it the labels file names the ids
        return None


def onnx_names(metadata: Mapping[str, str]) -> list[str] | None:
    """The class names of an ONNX export's metadata (``names``: ``{id: name}``), or None."""
    try:
        names = ast.literal_eval(metadata["names"])
        return [str(names[i]) for i in range(len(names))]
    except (KeyError, IndexError, TypeError, ValueError, SyntaxError):
        return None


def which_list(names: Sequence[str]) -> str | None:
    """``"coco"``, ``"yard"`` (``NAMES`` or an older, shorter version of it), or None."""
    names = tuple(names)
    if names == COCO_NAMES:
        return "coco"
    return "yard" if names and names == NAMES[: len(names)] else None


def fitting_names(names: Sequence[str], classes: int | None) -> tuple[list[str], str | None]:
    """``(names, None)``, or ``([], why)`` when the names cannot be the model's.

    ``classes`` is the class count of a YOLO26 head. None is a head that does not say (the SSD
    postprocess): it is refused only the yard list, which only a YOLO26 model was trained on.
    """
    names = list(names)
    while names and not names[-1]:  # blank lines at the end of a labels file
        names.pop()
    if classes is not None and len(names) != classes:
        return [], f"{len(names)} names for a model of {classes} classes"
    if classes is None and len(names) >= _YARD_MIN and which_list(names) == "yard":
        return [], "the yard list cannot name an SSD model's classes"
    return names, None
