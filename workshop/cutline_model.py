"""The cut-line segmenter: a small fully convolutional network the Alta's NPU can run whole.

It looks at the Pi camera frame the Alta already receives (``GET /api/v2/camera/npu-frame``: the
full frame stretched to 320 x 320, JPEG quality 70) and gives, at stride 8, one of three classes
per cell: ``cut`` (mown grass), ``uncut`` (standing grass) or ``not_grass``. The boundary between
the first two is the line of the last pass; ``backend/src/services/cutline_service.py`` fits it.

Every operation is one the Alta's NPU runs, as read from Mesa 25.0.7 (the ``mesa-teflon-delegate``
on the Alta, ``systemd/alta-npu/build-rootfs.sh``), ``tfl_device.c:PrepareDelegate``:

- ``CONV_2D`` and ``DEPTHWISE_CONV_2D`` with a bias, dilation 1, fused activation none or ReLU,
  and **per-tensor** quantization of input, weights, bias and output (per-axis is refused);
- ``ADD`` of two computed tensors (neither a constant).

Stride-2 convolutions are padded exactly as TensorFlow's ``SAME`` (zero before, one after for an
even input), the padding MobileNet's quantized graphs use and the Alta runs, so the exported
graph has no ``PAD`` op (25.0.7 accepts only a symmetric 1-pixel ``PAD``).

Two sizes share one layout: ``bandnet`` (16/32/64 channels, one residual block, receptive field
31 px) and ``wide`` (32/64/128, four blocks, 79 px). Both are compared in
``/home/kp/lawnberry-data/research/cutline/CUTLINE_PLAN.md``; neither is chosen yet.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

CLASS_NAMES: tuple[str, ...] = ("cut", "uncut", "not_grass")
INPUT_SIZE = 320  # /npu-frame?size=320
STRIDE = 8  # three stride-2 convolutions
# name -> (channel widths of the three stride-2 stages, residual blocks at stride 8)
ARCHS: dict[str, tuple[tuple[int, int, int], int]] = {
    "bandnet": ((16, 32, 64), 1),
    "wide": ((32, 64, 128), 4),
}


def same_pads(size: int, kernel: int, stride: int) -> tuple[int, int]:
    """TensorFlow ``SAME`` padding along one axis, as ``(before, after)``."""
    out = -(-size // stride)
    total = max((out - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


class SameConv(nn.Conv2d):
    """A convolution padded as TensorFlow ``SAME``, so it exports as one op with no ``PAD``."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int = 1, groups: int = 1):
        super().__init__(cin, cout, kernel, stride, padding=0, groups=groups, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel, stride = self.kernel_size[0], self.stride[0]
        top, bottom = same_pads(x.shape[-2], kernel, stride)
        left, right = same_pads(x.shape[-1], kernel, stride)
        if top or bottom or left or right:
            x = F.pad(x, (left, right, top, bottom))
        return super().forward(x)


class CutlineNet(nn.Module):
    """Three stride-2 convolutions, residual depthwise-separable blocks, a 1x1 class head.

    Input: ``N x 3 x H x W`` RGB in 0..1 (pixel / 255, no mean or scale: the exported graph's
    uint8 input then is the pixel itself). Output: ``N x classes x H/8 x W/8`` logits.
    """

    def __init__(self, arch: str = "wide", classes: int = len(CLASS_NAMES)):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}; one of {', '.join(ARCHS)}")
        (w0, w1, w2), blocks = ARCHS[arch]
        self.arch = arch
        self.classes = classes
        self.stem = SameConv(3, w0, 3, 2)
        self.down1 = SameConv(w0, w1, 3, 2)
        self.down2 = SameConv(w1, w2, 3, 2)
        self.dw = nn.ModuleList(SameConv(w2, w2, 3, 1, groups=w2) for _ in range(blocks))
        self.pw = nn.ModuleList(nn.Conv2d(w2, w2, 1) for _ in range(blocks))
        self.head = nn.Conv2d(w2, classes, 1)

    @property
    def blocks(self) -> int:
        return len(self.dw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem(x))
        x = F.relu(self.down1(x))
        x = F.relu(self.down2(x))
        for dw, pw in zip(self.dw, self.pw, strict=True):
            x = x + F.relu(pw(F.relu(dw(x))))
        return self.head(x)


def build(arch: str, classes: int = len(CLASS_NAMES)) -> CutlineNet:
    return CutlineNet(arch, classes)


def load_checkpoint(path: str, map_location: str = "cpu") -> CutlineNet:
    """A network saved by ``workshop.train_cutline`` (``{"arch", "classes", "state_dict"}``)."""
    data = torch.load(path, map_location=map_location, weights_only=True)
    model = CutlineNet(data["arch"], int(data["classes"]))
    model.load_state_dict(data["state_dict"])
    return model.eval()


__all__ = [
    "ARCHS",
    "CLASS_NAMES",
    "INPUT_SIZE",
    "STRIDE",
    "CutlineNet",
    "SameConv",
    "build",
    "load_checkpoint",
    "same_pads",
]
