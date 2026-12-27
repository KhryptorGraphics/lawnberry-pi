"""Shared perception code for the hosts beside the Pi that run the yard detector.

The Alta runs it as TFLite, the GPU machine as ONNX. The class names, and the decoder of the
six-tensor YOLO26 head, live here and are copied to both hosts by their installers - one
definition of what a box means, not two that drift. The Pi imports the class lists to name the
Alta's boxes; its own Hailo HEF is decoded by ``backend/src/drivers/ai/yolo26.py``.
"""

from __future__ import annotations

from .classes import HARD_STOP, NAMES
from .yolo26 import Detection, ModelError, decode, group_outputs

__all__ = [
    "HARD_STOP",
    "NAMES",
    "Detection",
    "ModelError",
    "decode",
    "group_outputs",
]
