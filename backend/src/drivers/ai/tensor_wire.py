"""Tensors on the camera service's JSON-lines socket (the VLA's ``infer_vla``).

One tensor is ``{"dtype": "float32", "shape": [1, 224, 224, 3], "data": "<base64>"}``: the raw
bytes of a C-ordered array, base64 so it rides in one JSON line. Only the two element types the
Hailo vstreams use are accepted, and the size of what a peer may make the receiver allocate is
bounded before anything is decoded (the socket is open to every local user).
"""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

DTYPES = ("float32", "uint8")
#: Bytes one request may carry, all tensors together. A 224x224x3 float32 frame is 0.6 MB.
MAX_TENSOR_BYTES = 4 * 1024 * 1024
MAX_TENSORS = 8
MAX_RANK = 6


class TensorWireError(ValueError):
    """A tensor payload that does not decode to what it says it is."""


def encode_tensors(tensors: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """``tensors`` as JSON-ready entries; refuses an element type the receiver would refuse."""
    out: dict[str, dict[str, Any]] = {}
    for name, value in tensors.items():
        array = np.ascontiguousarray(value)
        if array.dtype.name not in DTYPES:
            raise TensorWireError(f"tensor {name!r} is {array.dtype.name}, not one of {DTYPES}")
        out[name] = {
            "dtype": array.dtype.name,
            "shape": list(array.shape),
            "data": base64.b64encode(array.tobytes()).decode("ascii"),
        }
    return out


def decode_tensors(payload: Any, max_bytes: int = MAX_TENSOR_BYTES) -> dict[str, np.ndarray]:
    """The arrays in ``payload`` (as ``encode_tensors`` made it), each a fresh writable copy.

    Raises ``TensorWireError`` naming the tensor and what is wrong with it: not a mapping, an
    element type outside ``DTYPES``, a shape that is not a short list of non-negative integers, a
    byte count that does not match the shape, or more than ``max_bytes`` in all.
    """
    if not isinstance(payload, Mapping) or not payload:
        raise TensorWireError("tensors must be a non-empty mapping of name to tensor")
    if len(payload) > MAX_TENSORS:
        raise TensorWireError(f"at most {MAX_TENSORS} tensors per request")
    total = 0
    out: dict[str, np.ndarray] = {}
    for name, entry in payload.items():
        if not isinstance(name, str) or not isinstance(entry, Mapping):
            raise TensorWireError("every tensor is a name and a mapping")
        dtype, shape, data = entry.get("dtype"), entry.get("shape"), entry.get("data")
        if dtype not in DTYPES:
            raise TensorWireError(f"tensor {name!r}: dtype must be one of {DTYPES}")
        if (
            not isinstance(shape, list)
            or len(shape) > MAX_RANK
            or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)
        ):
            raise TensorWireError(f"tensor {name!r}: shape must be a list of non-negative ints")
        if not isinstance(data, str):
            raise TensorWireError(f"tensor {name!r}: data must be a base64 string")
        expected = math.prod(shape) * np.dtype(dtype).itemsize
        total += expected
        if total > max_bytes:
            raise TensorWireError(f"tensors exceed {max_bytes} bytes")
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise TensorWireError(f"tensor {name!r}: data is not base64") from None
        if len(raw) != expected:
            raise TensorWireError(
                f"tensor {name!r}: {len(raw)} bytes, shape {shape} of {dtype} needs {expected}"
            )
        out[name] = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    return out


__all__ = [
    "DTYPES",
    "MAX_TENSOR_BYTES",
    "TensorWireError",
    "decode_tensors",
    "encode_tensors",
]
