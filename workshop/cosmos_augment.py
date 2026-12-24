"""Cosmos Transfer 2.5-2B: turn Isaac frames into photograph-looking frames, labels untouched.

Isaac renders a clean, lit, perfectly-textured scene; a mower camera sees glare, motion blur,
dust and a lawn that is not a shader. Cosmos Transfer rewrites the *appearance* of a frame from
edge/segmentation control while keeping its geometry, so the boxes stay valid: the label file is
copied byte for byte and only ``images/`` is rewritten.

    python -m workshop.cosmos_augment --sdg $LB/data/sdg/v3 --out $LB/data/sdg/v3_cosmos

**Gated on purpose.** The weights sit behind an accepted licence on Hugging Face
(``nvidia/Cosmos-Transfer2.5-2B``); until that gate is clicked the model is not in ``$HF_HOME``,
and this step prints ``blocked: HF gate for nvidia/Cosmos-Transfer2.5-2B`` and exits **0**
without writing anything. Exiting 0 is deliberate: the training step consumes the augmented
directory only when it exists, so a blocked augmentation is a smaller dataset, not a failed run.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

MODEL_ID = "nvidia/Cosmos-Transfer2.5-2B"
#: What Cosmos is asked for: the scene as a mower camera sees it in daylight.
DEFAULT_PROMPT = (
    "a photo from a robot mower's camera in a suburban yard, daylight, realistic lens, "
    "natural grass and soil texture"
)
IMG_EXTS = (".jpg", ".jpeg", ".png")


def hf_home(explicit: str | None = None) -> Path:
    """The Hugging Face cache root: ``--hf-home``, else ``$HF_HOME``, else the default."""
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def model_cached(home: Path) -> bool:
    """True when the weights are in the cache (the licence gate is not a file, the result is)."""
    snapshot = f"models--{MODEL_ID.replace('/', '--')}"
    return (home / "hub" / snapshot).is_dir() or (home / snapshot).is_dir()


def frames(source: Path) -> Iterator[Path]:
    """Every image of a YOLO source, split layout or flat."""
    for root in (source / "images",):
        if not root.is_dir():
            return
        yield from sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_of(source: Path, image: Path) -> Path | None:
    """The label file that belongs to ``image`` (``labels/<split>/x.txt`` or ``labels/x.txt``)."""
    relative = image.relative_to(source / "images")
    for candidate in (
        source / "labels" / relative.with_suffix(".txt"),  # images/<split>/x.jpg
        source / "labels" / f"{relative.stem}.txt",  # flat images/x.jpg
    ):
        if candidate.exists():
            return candidate
    return None


def transfer(
    source: Path,
    out: Path,
    render: Callable[[Path, str], object],
    *,
    prompt: str = DEFAULT_PROMPT,
    limit: int | None = None,
) -> dict:
    """Rewrite every frame's appearance into ``out``; labels are copied unchanged.

    ``render`` is injected so the copying, the naming and the label handling are testable
    without the model: it takes the frame and the prompt and returns a PIL image.
    """
    images_out = out / "images"
    labels_out = out / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    for image in frames(source):
        if limit is not None and written >= limit:
            break
        label = label_of(source, image)
        if label is None:
            skipped += 1
            continue  # an image without a label is not training data
        augmented = render(image, prompt)
        target = images_out / image.relative_to(source / "images")
        target.parent.mkdir(parents=True, exist_ok=True)
        augmented.save(target, quality=95)
        label_target = labels_out / label.relative_to(source / "labels")
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(label, label_target)
        written += 1
    return {"written": written, "skipped": skipped, "out": str(out)}


def build_renderer(home: Path) -> Callable[[Path, str], object]:
    """The Cosmos Transfer pipeline, built once (imports the model stack lazily)."""
    from diffusers import CosmosTransferPipeline  # noqa: F401 - the stack is optional here
    from PIL import Image

    pipe = CosmosTransferPipeline.from_pretrained(MODEL_ID, cache_dir=str(home))

    def render(path: Path, prompt: str) -> object:
        image = Image.open(path).convert("RGB")
        return pipe(prompt=prompt, image=image, num_inference_steps=28).images[0]

    return render


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cosmos Transfer 2.5-2B appearance transfer for Isaac SDG frames."
    )
    parser.add_argument(
        "--sdg",
        action="append",
        default=[],
        metavar="DIR",
        help="an Isaac SDG set (images/ + labels/); repeatable",
    )
    parser.add_argument("--out", required=True, metavar="DIR", help="where the frames go")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--limit", type=int, default=None, help="stop after N frames (a preview)")
    parser.add_argument("--hf-home", default=None, help="override $HF_HOME")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sources = [Path(path) for path in args.sdg]
    missing = [str(path) for path in sources if not path.is_dir()]
    if not sources or missing:
        print(
            f"REFUSING: not a directory: {', '.join(missing) or '(no --sdg given)'}",
            file=sys.stderr,
        )
        return 2
    home = hf_home(args.hf_home)
    if not model_cached(home):
        # Not a failure: the licence gate has not been clicked, so the weights were never
        # downloaded. Training proceeds on the Isaac frames alone.
        print(f"blocked: HF gate for {MODEL_ID}")
        print(f"         looked in {home}; accept the licence and download the weights first")
        return 0
    render = build_renderer(home)
    for source in sources:
        target = Path(args.out) / source.name
        result = transfer(source, target, render, prompt=args.prompt, limit=args.limit)
        print(
            f"{source} -> {target}: {result['written']} frames, "
            f"{result['skipped']} skipped (no label)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
