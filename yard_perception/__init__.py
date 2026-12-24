"""Shared perception code for the hosts that run the yard detector as TFLite.

The Alta's NPU and the Thor both decode the same six-tensor YOLO26 head, so the decoder and the
class names live here and are copied to both hosts by their installers - one definition of what
a box means, not two that drift. The Pi imports the class lists to name the Alta's boxes; its
own Hailo HEF is decoded by ``backend/src/drivers/ai/yolo26.py``.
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
