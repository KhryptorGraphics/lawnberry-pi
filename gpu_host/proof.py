"""Proof that an installed training environment works on this machine, with the card and without.

Run by ``python3 -m gpu_host install training`` with the new environment's own Python. A build for
another card imports without a word and fails at its first operation, and a package built for a
newer processor dies with "illegal instruction": so everything is used once, and the results of the
card are compared with the processor's.
"""

from __future__ import annotations

import importlib
import sys

from .card import CardError, lease
from .tracks import NoTrack, detect

PACKAGES = (
    "torchvision",
    "ultralytics",
    "transformers",
    "polars",
    "onnx",
    "onnxruntime",
    "cv2",
    "imagehash",
    "shapely",
    "pydantic",
    "tensorflow",
)
#: Room for the proof itself; it uses about half of it.
NEEDS_MIB = 1500


def packages() -> None:
    for name in PACKAGES:
        module = importlib.import_module(name)
        print(f"  {name} {getattr(module, '__version__', '')}".rstrip())


def on_the_card() -> None:
    import torch

    capability = "sm_" + "".join(map(str, torch.cuda.get_device_capability(0)))
    if capability not in torch.cuda.get_arch_list():
        raise SystemExit(f"torch {torch.__version__} holds no code for {capability}")
    device = torch.device("cuda")
    torch.manual_seed(1)
    picture = torch.rand(2, 3, 128, 128)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(16, 4, 3, padding=1)
    )
    expected = net(picture)
    net.to(device)
    off = (net(picture.to(device)).cpu() - expected).abs().max().item()
    if off > 1e-4:
        raise SystemExit(f"the card computes wrongly: {off:.2e} off the processor's result")
    # One training step as Ultralytics does it: fp16, which every card here has in hardware.
    optimiser = torch.optim.SGD(net.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    for _ in range(20):
        optimiser.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = (net(picture.to(device)) - 0.5).pow(2).mean()
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        losses.append(loss.item())
    if not losses[-1] < losses[0]:
        raise SystemExit(f"training does not learn: loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(
        f"  torch {torch.__version__} on {torch.cuda.get_device_name(0)} ({capability}): "
        f"{off:.0e} off the processor, loss {losses[0]:.3f} -> {losses[-1]:.3f}"
    )


def main() -> int:
    print("packages on this processor:")
    packages()
    print("on the card:")

    def say(text: str) -> None:
        print(f"  {text}", flush=True)

    try:
        with lease(NEEDS_MIB, detect().switcher(), wait_s=600.0, say=say):
            on_the_card()
    except (CardError, NoTrack) as exc:
        print(f"NOT PROVEN on the card: {exc}", file=sys.stderr)
        return 4
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
