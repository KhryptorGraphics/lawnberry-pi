"""Ignore rows: places where a photo does not say whether an object of a class is there.

A data set may hold, next to ``images/`` and ``labels/``, a folder ``ignore/`` with the file names
of ``labels/``. A row there is ``<class id> <cx> <cy> <w> <h>``, normalized like a label row. It
does not say that an object is there, and it does not say that none is: a teacher model saw
something there that no label has, or the photo's source does not label that class. Without the
row the library trains that spot as background for the class.

The trainer of :func:`ignore_trainer` gives those rows to the training photos, as class id
``c + nc``, so that mosaic, flips and the other augmentations move them with the picture. Its loss
takes them out again before any box is assigned, and does one thing with them: where an anchor's
centre lies inside an ignore box of class c and no real box gave that anchor a score for c, the
class loss for c is zero there. Everything else is the library's: real boxes are learned as
before, the other classes are trained as before at the same place, validation never sees an ignore
row, and the checkpoints hold nothing of this module.

torch and ultralytics are imported inside the functions: the simulation suite has neither.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

IGNORE_DIR = "ignore"


def ignore_path(image_path: str | Path) -> Path:
    """The ignore file of a photo: its last ``images`` folder replaced by ``ignore``, as ``.txt``.

    The library names a photo's label file the same way. A path without an ``images`` folder has
    no ignore file that could be told from its label file, so it raises ``ValueError``.
    """
    parts = Path(image_path).parts
    for i in range(len(parts) - 2, -1, -1):  # a folder, never the file's own name
        if parts[i] == "images":
            return Path(*parts[:i], IGNORE_DIR, *parts[i + 1 :]).with_suffix(".txt")
    raise ValueError(f"{image_path}: no images/ folder on this path, so no place for ignore rows")


def read_ignore_rows(path: str | Path, nc: int) -> np.ndarray:
    """The rows of one ignore file as ``(n, 5)`` float32: class id, cx, cy, w, h.

    A missing or empty file has none. A row that is not five numbers, a class id that is not a
    whole number from 0 to ``nc - 1``, or a coordinate outside [0, 1] raises ``ValueError``.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        text = ""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            values = [float(field) for field in fields]
        except ValueError:
            values = []
        if not (
            len(values) == 5
            and 0 <= values[0] < nc
            and values[0].is_integer()
            and all(0 <= value <= 1 for value in values[1:])
        ):
            raise ValueError(
                f"{path}:{number}: not an ignore row (class id 0..{nc - 1}, then cx cy w h "
                f"in [0, 1]): {line!r}"
            )
        rows.append(values)
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def _corners(cx: float, cy: float, w: float, h: float) -> np.ndarray:
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    return np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2)), dtype=np.float32)


def append_ignore_rows(labels: Iterable[dict], nc: int) -> int:
    """Give each label dict of a built dataset its photo's ignore rows, with class id ``c + nc``.

    Returns how many rows were added. A dict that already has ids of ``nc`` or above is left as it
    is: the library drops a photo whose label file has one, so only this function puts them there.
    """
    added = 0
    for label in labels:
        if (label["cls"] >= nc).any():
            continue
        rows = read_ignore_rows(ignore_path(label["im_file"]), nc)
        if not len(rows):
            continue
        label["cls"] = np.concatenate((label["cls"], rows[:, :1] + nc))
        label["bboxes"] = np.concatenate((label["bboxes"], rows[:, 1:]))
        if label.get("segments"):  # polygon labels: the library wants a polygon for every box
            label["segments"] = [*label["segments"], *(_corners(*box) for box in rows[:, 1:])]
        added += len(rows)
    return added


def _only(rows: dict, keep, *keys: str) -> dict:
    """``rows`` with the arrays under ``keys`` cut down to ``keep``; ``rows`` itself unchanged."""
    return {**rows, **{key: rows[key][keep] for key in keys}}


def ignore_mask(points, images, classes, boxes, batch_size: int, nc: int):
    """``(batch_size, anchors, nc)`` bool: True where an anchor's centre is in an ignore box.

    ``points`` are the anchor centres ``(anchors, 2)`` as x, y; ``boxes`` the ignore boxes
    ``(n, 4)`` as x1, y1, x2, y2 in the same unit; ``images`` and ``classes`` their picture in
    the batch and their class id.
    """
    import torch

    x, y = points.unbind(1)
    x1, y1, x2, y2 = boxes[:, :, None].unbind(1)
    cell = images * nc + classes
    hits = torch.zeros(batch_size * nc, len(points), dtype=torch.int16, device=points.device)
    # In slices: a batch can hold thousands of rows, and rows x anchors must not be one tensor.
    for start in range(0, len(boxes), 1024):
        part = slice(start, start + 1024)
        inside = (x >= x1[part]) & (x <= x2[part]) & (y >= y1[part]) & (y <= y2[part])
        hits.index_add_(0, cell[part], inside.to(torch.int16))
    return (hits > 0).view(batch_size, nc, len(points)).transpose(1, 2)


@cache
def _loss_class() -> type:
    import torch
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.ops import xywh2xyxy
    from ultralytics.utils.tal import make_anchors

    class IgnoreBCE:
        """The library's class loss per anchor and class, zero in the ignored cells."""

        def __init__(self, bce):
            self.bce = bce
            self.ignored = None  # ignore_mask() while a batch with ignore rows is scored

        def __call__(self, scores, targets):
            loss = self.bce(scores, targets)
            if self.ignored is None:
                return loss
            return loss.masked_fill(self.ignored & (targets == 0), 0.0)

    class IgnoreDetectionLoss(v8DetectionLoss):
        """``v8DetectionLoss`` for a batch that may hold ignore rows (class ids >= nc)."""

        def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
            super().__init__(model, tal_topk, tal_topk2)
            self.bce = IgnoreBCE(self.bce)
            self.ignore_rows = 0  # how many this criterion has been given

        def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
            cls = batch["cls"].view(-1)
            ignore = cls >= self.nc
            count = int(ignore.sum())
            if not count:
                return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
            self.ignore_rows += count
            feats = preds["feats"]
            anchors, strides = make_anchors(feats, self.stride, 0.5)  # the library's anchors
            imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=torch.float)
            imgsz *= self.stride[0]  # height, width in pixels
            boxes = batch["bboxes"][ignore].to(self.device).float() * imgsz[[1, 0, 1, 0]]
            self.bce.ignored = ignore_mask(
                (anchors * strides).float(),
                batch["batch_idx"][ignore].long().to(self.device),
                cls[ignore].long().to(self.device) - self.nc,
                xywh2xyxy(boxes),
                preds["scores"].shape[0],
                self.nc,
            )
            real = _only(batch, ~ignore, "batch_idx", "cls", "bboxes")
            try:
                return super().get_assigned_targets_and_loss(preds, real, **assign_kwargs)
            finally:
                self.bce.ignored = None

    return IgnoreDetectionLoss


def ignore_criterion(model):
    """The library's detection loss for ``model``, with ignore rows honoured.

    Built as ``DetectionModel.init_criterion`` builds the library's: ``E2ELoss`` over both
    branches for a head with a one-to-one branch, else the one loss alone.
    """
    from ultralytics.utils.loss import E2ELoss

    loss = _loss_class()
    if getattr(model.model[-1], "one2one_cv2", None) is not None:
        return E2ELoss(model, loss_fn=loss)
    return loss(model)


def ignore_trainer(base: type) -> type:
    """A subclass of ``base``, a ``DetectionTrainer``, that trains with the ignore rows."""
    from ultralytics.utils import LOGGER
    from ultralytics.utils.loss import E2ELoss
    from ultralytics.utils.torch_utils import unwrap_model

    class IgnoreTrainer(base):
        def _build_train_pipeline(self):
            # Here and not in build_dataset: the library sets max_det from the training labels
            # inside this call, and builds throwaway training datasets outside it.
            super()._build_train_pipeline()
            labels = self.train_loader.dataset.labels
            added = append_ignore_rows(labels, self.data["nc"])
            LOGGER.info(f"ignore rows: {added} for {len(labels)} training photos")
            self.train_loader.reset()  # a worker started before this would not have them

        def _setup_train(self):
            super()._setup_train()  # a resumed run gets its faded branch weights in here
            model = unwrap_model(self.model)
            model = getattr(model, "student_model", model)  # distillation: the student's loss
            library = getattr(model, "criterion", None)
            criterion = ignore_criterion(model)
            if isinstance(library, E2ELoss):
                criterion.updates, criterion.o2m, criterion.o2o = (
                    library.updates,
                    library.o2m,
                    library.o2o,
                )
            model.criterion = criterion  # on the live model only: checkpoints hold the EMA

        def _load_checkpoint_state(self, ckpt):
            super()._load_checkpoint_state(ckpt)  # makes a new EMA as a copy of the live model
            if self.ema:  # after a NaN that copy has our loss, and the EMA is what is saved
                ema = self.ema.ema
                getattr(ema, "student_model", ema).criterion = None

        def get_class_counts(self):
            return super().get_class_counts()[: self.data["nc"]]

        def plot_training_labels(self):
            dataset, nc = self.train_loader.dataset, self.data["nc"]
            labels = dataset.labels
            dataset.labels = [
                _only(label, label["cls"][:, 0] < nc, "cls", "bboxes") for label in labels
            ]
            try:
                super().plot_training_labels()
            finally:
                dataset.labels = labels

        def plot_training_samples(self, batch, ni):
            real = batch["cls"].view(-1) < self.data["nc"]
            super().plot_training_samples(_only(batch, real, "batch_idx", "cls", "bboxes"), ni)

    return IgnoreTrainer
