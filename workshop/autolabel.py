"""W2 auto-labeling (offline, on either GPU machine).

    python3 -m gpu_host run labelling --wait 60 -- \
      "$(python3 -m gpu_host env training)/bin/python" -m workshop.autolabel \
        --frames DIR --out DATASET_DIR

1. Sample: perceptual-hash dedup keeps a frame only if it differs from the
   last kept frame by >= ``--min-hamming`` bits.
2. Propose: MM Grounding DINO large (Apache-2.0, open weights) with the
   phrases in ``workshop/classes.py``, in as many prompts as its text limit takes.
3. Write YOLO labels plus ``review.jsonl`` (every box ``reviewed: false``).
   Human review flips boxes to reviewed/corrected; ``workshop.review`` refuses
   to export a dataset with unreviewed boxes, a missing manifest, a label file
   that disagrees with ``review.jsonl``, or missing spot checks.

The output folder is versioned by ``manifest.json`` (model id, revision,
thresholds, input hashes) so a run is reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .classes import CLASSES
from .detector_eval import iou

MODEL_ID = "openmmlab-community/mm_grounding_dino_large_all"
#: What the model reads of a prompt. It drops the rest without a word.
MAX_TOKENS = 256
#: Boxes that overlap more than this are one object.
SAME_OBJECT = 0.9


def dedup(frames: list[Path], min_hamming: int) -> list[Path]:
    import imagehash
    from PIL import Image

    kept, last = [], None
    for f in frames:
        h = imagehash.phash(Image.open(f))
        if last is None or h - last >= min_hamming:
            kept.append(f)
            last = h
    return kept


def to_yolo(box, w: int, h: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = max(0.0, x0), min(float(w), x1)
    y0, y1 = max(0.0, y0), min(float(h), y1)
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def prompt_lookup() -> dict[str, int]:
    """Map every prompt phrase to its class index."""
    out = {}
    for i, c in enumerate(CLASSES):
        for phrase in c.prompt.split(" . "):
            out[phrase.strip()] = i
    return out


@dataclass(frozen=True, slots=True)
class Prompt:
    text: str
    length: int
    #: Of every phrase: its class, and where its tokens stand.
    classes: list[int]
    tokens: list[list[int]]


def build_prompt(tokenizer, phrases: dict[str, int]) -> Prompt:
    text = ". ".join(phrases) + "."
    spans = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    tokens, start = [], 0
    for phrase in phrases:
        end = start + len(phrase)
        tokens.append([i for i, (a, b) in enumerate(spans) if start <= a < b <= end])
        start = end + len(". ")
    return Prompt(text, len(spans), list(phrases.values()), tokens)


def prompts(tokenizer, max_tokens: int = MAX_TOKENS) -> list[Prompt]:
    """Every phrase, in as few prompts as fit. A class stays whole, or it would be found twice."""
    by_class: dict[int, list[str]] = {}
    for phrase, cls in prompt_lookup().items():
        by_class.setdefault(cls, []).append(phrase)
    out: list[Prompt] = []
    taken: dict[str, int] = {}
    for cls, phrases in by_class.items():
        more = dict.fromkeys(phrases, cls)
        if taken and build_prompt(tokenizer, taken | more).length > max_tokens:
            out.append(build_prompt(tokenizer, taken))
            taken = {}
        taken |= more
    return [*out, build_prompt(tokenizer, taken)]


def best_phrase(logits, prompt: Prompt):
    """Of every box: the score of its best phrase, and which one that is.

    A phrase scores the mean of its tokens, as the model was trained.
    """
    import torch

    probs = logits.sigmoid()
    return torch.stack([probs[:, where].mean(-1) for where in prompt.tokens], -1).max(-1)


def one_per_object(found: list[tuple]) -> list[tuple]:
    """``(score, class, box)``, best first; an object two prompts name keeps the better name."""
    kept: list[tuple] = []
    for score, cls, box in sorted(found, reverse=True):
        if all(iou(box, other) <= SAME_OBJECT for *_, other in kept):
            kept.append((score, cls, box))
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-hamming", type=int, default=6)
    # 36 COCO photos (the model learned from COCO, so other photos will be harder), 54 people: 0.25
    # finds 45 of them (10 boxes too many), 0.35 only 28 (3). Whoever checks the boxes sees a wrong
    # one at once, but has to look for a missing one.
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    import transformers
    from PIL import Image, ImageOps
    from torchvision.ops import box_convert
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    frames = sorted(a.frames.glob("*.jpg")) + sorted(a.frames.glob("*.png"))
    kept = dedup(frames, a.min_hamming)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(a.device).eval()
    asked = prompts(proc.tokenizer)
    review = (a.out / "review.jsonl").open("w")
    digest = hashlib.sha256()
    for f in kept:
        digest.update(f.read_bytes())
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        found = []
        for prompt in asked:
            inp = proc(images=img, text=prompt.text, return_tensors="pt").to(a.device)
            with torch.inference_mode():
                out = model(**inp)
            scores, which = best_phrase(out.logits[0], prompt)
            keep = scores > a.threshold
            boxes = box_convert(out.pred_boxes[0][keep], "cxcywh", "xyxy").cpu()
            boxes *= torch.tensor([*img.size, *img.size])
            classes = [prompt.classes[i] for i in which[keep].tolist()]
            found += zip(scores[keep].tolist(), classes, boxes.tolist(), strict=True)
        rows = []
        for s, cls, box in one_per_object(found):
            cx, cy, bw, bh = to_yolo(box, *img.size)
            rows.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            review.write(
                json.dumps(
                    {
                        "image": f.name,
                        "cls": cls,
                        "score": round(s, 3),
                        "yolo": [cx, cy, bw, bh],
                        "reviewed": False,
                    }
                )
                + "\n"
            )
        img.save(a.out / "images" / f.name, quality=95)
        (a.out / "labels" / f"{f.stem}.txt").write_text("\n".join(rows))
    review.close()
    (a.out / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "autolabel",
                "model": MODEL_ID,
                "prompts": [prompt.text for prompt in asked],
                "transformers": transformers.__version__,
                "threshold": a.threshold,
                "min_hamming": a.min_hamming,
                "frames_in": len(frames),
                "frames_kept": len(kept),
                "input_sha256": digest.hexdigest(),
                "classes": [c.name for c in CLASSES],
            },
            indent=2,
        )
    )
    print(f"kept {len(kept)}/{len(frames)} frames -> {a.out}")


if __name__ == "__main__":
    main()
