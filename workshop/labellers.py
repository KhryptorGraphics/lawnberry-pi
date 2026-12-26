"""The two models that label the mower's own pictures, and how far each can be trusted.

Both learned from real photos only (owner's rule: no model trained on generated pictures) and from
different ones, so what both see is rarely a mistake of either. ``labellers.json`` holds, per class,
the score from which a box was right in 95, 90, 80 and 50 of 100 cases on photos with human boxes
that the model had not seen (LLMDet 2,460 photos, OWLv2 3,232). The scores belong to exactly these
phrases, prompt groups and files, so ``sure_scores`` refuses others. Most classes have none: too few
human boxes.

Everything heavy is imported inside, so the Pi and the tests can read the module without PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from .classes import CLASSES, NAMES

#: Hugging Face name and revision; both Apache-2.0.
MODELS = {
    "owlv2": (
        "google/owlv2-large-patch14-ensemble",
        "95e26936e865f87db1742128404b3c035d47d89d",
    ),
    "llmdet": ("iSEE-Laboratory/llmdet_large", "bec37f296f05b22f6c6b39bc05a6c611239f4e31"),
}
#: The weakest score that is written down.
MIN_SCORE = {"owlv2": 0.03, "llmdet": 0.05}
SURE = Path(__file__).with_name("labellers.json")
#: Two boxes of one class that overlap more than this are one find of one model.
NMS_IOU, MAX_BOXES = 0.5, 300
#: LLMDet reads at most 256 tokens; classes are packed whole into groups of this many.
GROUP_TOKENS = 200
#: What OWLv2 is shown: a square this wide, with CLIP's mean and spread of the three colours.
OWL_SIDE = 1008
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_SPREAD = (0.26862954, 0.26130258, 0.27577711)

#: What is asked differently from ``classes.py``: phrases that would find a thing twice or under
#: the wrong name, and phrases that name it better.
LEFT_OUT = {
    ("toy", "ball"),
    ("bucket", "pot"),
    ("bucket", "plant pot"),
    ("stairs", "step"),
    ("glass", "bottle"),
    ("tree", "tree trunk"),
}
ADDED = {
    "toy": ["teddy bear", "frisbee"],
    "planter": ["potted plant", "flower pot"],
    "furniture": ["couch"],
    "bin": ["trash can"],
    "glass": ["glass bottle"],
    "tree": ["tree"],
}
#: Kinds of ground belong to the ground model.
GROUND_TIER, NOT_ASKED = 4, {"unknown_obstacle"}
TEMPLATES = (
    "a photo of a {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a cropped photo of a {}.",
    "a close-up photo of a {}.",
    "a photo of a {} outdoors.",
)

#: x0, y0, x1, y1 in pixels, score, class
Row = list[float]


def phrases() -> list[tuple[str, int]]:
    """Every phrase that is asked for, with its class."""
    asked, seen = [], set()
    for i, c in enumerate(CLASSES):
        if c.tier == GROUND_TIER or c.name in NOT_ASKED:
            continue
        for phrase in [p.strip() for p in c.prompt.split(" . ")] + ADDED.get(c.name, []):
            if (c.name, phrase) in LEFT_OUT:
                continue
            if phrase in seen:
                raise ValueError(f"{phrase!r} is asked for under two classes")
            seen.add(phrase)
            asked.append((phrase, i))
    return asked


def digest(asked: list[tuple[str, int]]) -> str:
    return hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()[:16]


def sure_scores() -> dict[str, dict[int, dict[float, float]]]:
    """Per model and class: how many of 100 boxes are right, from which score."""
    body = json.loads(SURE.read_text(encoding="utf-8"))
    if (now := digest(phrases())) != body["phrases"]:
        raise SystemExit(
            f"the phrases have changed ({now}, measured with {body['phrases']}): the scores in "
            f"{SURE.name} do not hold for them. Measure both models again first"
        )
    return {
        model: {
            NAMES.index(name): {float(share): score for share, score in levels.items()}
            for name, levels in per_class.items()
        }
        for model, per_class in body["scores"].items()
    }


def _tidy(xyxy, scores, classes: list[int], floor: float, w: int, h: int) -> list[Row]:
    """Boxes ``(n, 4)`` with their scores ``(n, classes)`` to rows, best first."""
    import torch
    from torchvision.ops import batched_nms

    flat = scores.flatten()
    count = min(int((flat >= floor).sum()), 4000)
    if not count:
        return []
    top, index = flat.topk(count)
    which, column = index // scores.shape[1], index % scores.shape[1]
    boxes = xyxy[which].clone()
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
    ok = (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
    boxes, top, column = boxes[ok], top[ok], column[ok]
    keep = batched_nms(boxes, top, column, NMS_IOU)[:MAX_BOXES]
    names = torch.tensor(classes, device=column.device)[column[keep]]
    return [
        [*(round(v, 1) for v in box), round(score, 4), cls]
        for box, score, cls in zip(
            boxes[keep].tolist(), top[keep].tolist(), names.tolist(), strict=True
        )
    ]


def owl_pixels(picture, device):
    """An RGB ``PIL`` picture as OWLv2 was measured with it.

    Written out because the library changed it: transformers 4 fills the square with grey,
    transformers 5, with which the scores were measured, with black.
    """
    import torch
    from torchvision.transforms.v2 import functional as tv

    w, h = picture.size
    side = max(w, h)
    pixels = tv.pil_to_tensor(picture)[None].to(device).float() / 255
    pixels = tv.pad(pixels, [0, 0, side - w, side - h], fill=0.0)
    if (blur := (side / OWL_SIDE - 1) / 2) > 0:
        kernel = 2 * math.ceil(3 * blur) + 1
        pixels = tv.gaussian_blur(pixels, [kernel, kernel], [blur, blur])
    linear = tv.InterpolationMode.BILINEAR
    pixels = tv.resize(pixels, [OWL_SIDE, OWL_SIDE], interpolation=linear, antialias=False)
    mean, spread = (torch.tensor(v, device=device)[:, None, None] for v in (CLIP_MEAN, CLIP_SPREAD))
    return (pixels - mean) / spread


def _corners(boxes):
    """Middle, width and height to two corners."""
    import torch

    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], -1)


class Owlv2:
    """OWLv2 L/14: a class scores its best phrase, a phrase the mean of seven sentences."""

    name = "owlv2"

    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoTokenizer, Owlv2ForObjectDetection

        where, revision = MODELS[self.name]
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(where, revision=revision)
        model = Owlv2ForObjectDetection.from_pretrained(where, revision=revision)
        self.model = model.to(self.device, self.dtype).eval()
        asked = phrases()
        self.classes = list(dict.fromkeys(c for _, c in asked))
        self.columns = [[j for j, (_, c) in enumerate(asked) if c == k] for k in self.classes]
        self.queries = self._read([phrase for phrase, _ in asked])

    def _read(self, asked: list[str]):
        import torch

        sentences = [t.format(phrase) for phrase in asked for t in TEMPLATES]
        tokens = self.tokenizer(
            sentences, padding="max_length", max_length=16, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            read = self.model.owlv2.get_text_features(**tokens)
        read = getattr(read, "pooler_output", read).float()  # transformers 5 wraps it
        read = torch.nn.functional.normalize(read, dim=-1)
        read = read.reshape(len(asked), len(TEMPLATES), -1).mean(1)
        return torch.nn.functional.normalize(read, dim=-1).to(self.dtype)

    def look(self, picture) -> list[Row]:
        """The rows of one RGB ``PIL`` picture."""
        import torch

        pixels = owl_pixels(picture, self.device).to(self.dtype)
        with torch.inference_mode():
            seen, _ = self.model.image_embedder(pixel_values=pixels)
            patches = seen.reshape(1, -1, seen.shape[-1])
            mask = torch.ones((1, len(self.queries)), dtype=torch.bool, device=self.device)
            logits, _ = self.model.class_predictor(patches, self.queries[None], mask)
            boxes = self.model.box_predictor(patches, seen)
        score = logits[0].float().sigmoid()
        score = torch.stack([score[:, columns].amax(-1) for columns in self.columns], -1)
        # The picture is padded to a square at the right and below; boxes are shares of its side.
        corners = _corners(boxes[0].float()) * max(picture.size)
        return _tidy(corners, score, self.classes, MIN_SCORE[self.name], *picture.size)


class Llmdet:
    """LLMDet-L (Grounding DINO): a phrase scores the mean of its tokens, a class its best one."""

    name = "llmdet"

    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoProcessor, MMGroundingDinoForObjectDetection

        where, revision = MODELS[self.name]
        self.device = torch.device(device)
        # Measured with bf16 on the Thor. The V100 has none and uses fp32.
        self.half = self.device.type == "cuda" and torch.cuda.is_bf16_supported(
            including_emulation=False
        )
        self.processor = AutoProcessor.from_pretrained(where, revision=revision)
        model = MMGroundingDinoForObjectDetection.from_pretrained(where, revision=revision)
        self.model = model.to(self.device).eval()
        self.groups = self._groups()

    def _group(self, asked: list[tuple[str, int]]) -> dict:
        text, spans = "", []
        for phrase, _ in asked:
            spans.append((len(text), len(text) + len(phrase)))
            text += f"{phrase}. "
        text = text.rstrip()
        read = self.processor.tokenizer(text, return_offsets_mapping=True)
        tokens = [
            [i for i, (a, b) in enumerate(read["offset_mapping"]) if start <= a < b <= end]
            for start, end in spans
        ]
        classes = list(dict.fromkeys(c for _, c in asked))
        columns = [[j for j, (_, c) in enumerate(asked) if c == k] for k in classes]
        ids = list(read["input_ids"])
        return {"text": text, "ids": ids, "tokens": tokens, "classes": classes, "columns": columns}

    def _groups(self) -> list[dict]:
        by_class: dict[int, list[tuple[str, int]]] = defaultdict(list)
        for phrase, c in phrases():
            by_class[c].append((phrase, c))
        groups, now = [], []
        for asked in by_class.values():
            if now and len(self._group(now + asked)["ids"]) > GROUP_TOKENS:
                groups.append(self._group(now))
                now = []
            now = now + asked
        return [*groups, self._group(now)]

    def look(self, picture) -> list[Row]:
        """The rows of one RGB ``PIL`` picture."""
        import torch

        rows: list[Row] = []
        for group in self.groups:
            asked = self.processor(images=picture, text=group["text"], return_tensors="pt")
            if asked["input_ids"][0].tolist() != group["ids"]:
                raise RuntimeError("the processor reads the phrases differently from the tokenizer")
            asked = {key: value.to(self.device) for key, value in asked.items()}
            half = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.half)
            with torch.inference_mode(), half:
                seen = self.model(**asked)
            score = seen.logits[0].float().sigmoid()
            score = torch.stack([score[:, where].mean(-1) for where in group["tokens"]], -1)
            score = torch.stack([score[:, columns].amax(-1) for columns in group["columns"]], -1)
            size = torch.tensor([*picture.size] * 2, dtype=torch.float32, device=self.device)
            corners = _corners(seen.pred_boxes[0].float()) * size
            rows += _tidy(corners, score, group["classes"], MIN_SCORE[self.name], *picture.size)
        return sorted(rows, key=lambda row: -row[4])[:MAX_BOXES]


LABELLERS = {"owlv2": Owlv2, "llmdet": Llmdet}
