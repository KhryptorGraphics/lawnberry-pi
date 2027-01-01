"""Ignore rows (workshop/ignore_bands.py): the file, the mask, the loss and the trainer."""

from __future__ import annotations

import subprocess
import sys
import types
import zipfile

import numpy as np
import pytest

from workshop.ignore_bands import (
    append_ignore_rows,
    ignore_criterion,
    ignore_mask,
    ignore_path,
    ignore_trainer,
    read_ignore_rows,
)

NC = 3
BRANCHES = ("one2many", "one2one")


def test_the_ignore_file_replaces_the_last_images_folder():
    assert ignore_path("/d/images/train/a.b.jpg").as_posix() == "/d/ignore/train/a.b.txt"
    assert ignore_path("/x/images/y/images/p.png").as_posix() == "/x/images/y/ignore/p.txt"
    assert ignore_path("images/a.jpg").as_posix() == "ignore/a.txt"
    with pytest.raises(ValueError, match="no images/ folder"):
        ignore_path("/d/photos/a.jpg")  # anything else would name the label file beside it


def test_a_missing_or_empty_ignore_file_has_no_rows(tmp_path):
    (tmp_path / "empty.txt").write_text("\n")
    for name in ("missing.txt", "empty.txt"):
        rows = read_ignore_rows(tmp_path / name, NC)
        assert rows.shape == (0, 5) and rows.dtype == np.float32


@pytest.mark.parametrize(
    "row",
    [
        "1 0.5 0.5 0.2",
        "1 0.5 0.5 0.2 0.2 0.1",
        "3 0.5 0.5 0.2 0.2",
        "-1 0.5 0.5 0.2 0.2",
        "1.5 0.5 0.5 0.2 0.2",
        "nan 0.5 0.5 0.2 0.2",
        "cat 0.5 0.5 0.2 0.2",
        "1 1.2 0.5 0.2 0.2",
        "1 0.5 -0.1 0.2 0.2",
    ],
)
def test_a_bad_ignore_row_is_refused_by_file_and_line(tmp_path, row):
    path = tmp_path / "rows.txt"
    path.write_text(f"0 0.5 0.5 1 1\n{row}\n")
    with pytest.raises(ValueError, match=r"rows\.txt:2:"):
        read_ignore_rows(path, NC)


def _label(root, name, rows, segments=()):
    if rows:
        (root / "ignore").mkdir(exist_ok=True)
        (root / "ignore" / f"{name}.txt").write_text("".join(f"{r}\n" for r in rows))
    return {
        "im_file": str(root / "images" / f"{name}.jpg"),
        "cls": np.array([[1]], dtype=np.float32),
        "bboxes": np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
        "segments": list(segments),
    }


def test_rows_are_appended_above_nc_and_only_once(tmp_path):
    labels = [
        _label(tmp_path, "a", ["0 0.25 0.25 0.5 0.5", "2 0.5 0.5 1 1"]),
        _label(tmp_path, "b", []),
    ]
    assert append_ignore_rows(labels, NC) == 2
    assert append_ignore_rows(labels, NC) == 0
    assert labels[0]["cls"].tolist() == [[1], [3], [5]]
    assert labels[0]["bboxes"][1:].tolist() == [[0.25, 0.25, 0.5, 0.5], [0.5, 0.5, 1, 1]]
    assert labels[0]["cls"].dtype == labels[0]["bboxes"].dtype == np.float32
    assert labels[1]["cls"].tolist() == [[1]]


def test_polygon_labels_get_a_polygon_for_each_ignore_box(tmp_path):
    triangle = np.array([[0.4, 0.4], [0.6, 0.4], [0.5, 0.6]], dtype=np.float32)
    label = _label(tmp_path, "a", ["0 0.25 0.5 0.5 1"], segments=[triangle])
    append_ignore_rows([label], NC)
    assert len(label["segments"]) == len(label["cls"]) == 2
    assert label["segments"][1].tolist() == [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]


def test_the_mask_covers_one_class_of_one_picture():
    torch = pytest.importorskip("torch")
    points = torch.tensor([[4.0, 4.0], [12.0, 4.0], [28.0, 28.0]])
    top, corner = [0.0, 0.0, 16.0, 8.0], [24.0, 24.0, 32.0, 32.0]
    mask = ignore_mask(  # 1500 rows over the same place, and after them one elsewhere
        points,
        images=torch.tensor([0] * 1500 + [1]),
        classes=torch.tensor([2] * 1500 + [0]),
        boxes=torch.tensor([top] * 1500 + [corner]),
        batch_size=2,
        nc=NC,
    )
    assert mask.shape == (2, 3, NC)
    assert mask.nonzero().tolist() == [[0, 0, 2], [0, 1, 2], [1, 2, 0]]


# ---- the loss, on a real YOLO26 head ----------------------------------------------------------


@pytest.fixture(scope="module")
def head():
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    model = DetectionModel("yolo26n.yaml", nc=NC, verbose=False)
    model.args = get_cfg()
    model.train()
    return model


def _preds(model):
    import torch

    torch.manual_seed(1)
    preds = model(torch.rand(2, 3, 64, 64))
    for branch in BRANCHES:
        preds[branch]["scores"].retain_grad()
    return preds


def _batch(*rows):
    """Rows of (picture, class id, cx, cy, w, h); ids of NC and above are ignore rows."""
    import torch

    table = torch.tensor(rows, dtype=torch.float).reshape(-1, 6)
    return {"batch_idx": table[:, 0], "cls": table[:, 1:2], "bboxes": table[:, 2:]}


def _inside(x1, y1, x2, y2):
    """Which of the 84 anchors of a 64 px picture have their centre in the box (pixels)."""
    import torch

    return torch.tensor(
        [
            x1 <= (x + 0.5) * s <= x2 and y1 <= (y + 0.5) * s <= y2
            for s in (8, 16, 32)
            for y in range(64 // s)
            for x in range(64 // s)
        ]
    )


def _spy_on_assigner(criterion):
    """Per branch, what the assigner was given and what it answered."""
    seen = {}
    for branch in BRANCHES:
        assigner = getattr(criterion, branch).assigner

        def record(*args, _forward=assigner.forward, _branch=branch, **kwargs):
            out = _forward(*args, **kwargs)
            seen[_branch] = {"labels": args[3][args[5].bool()], "scores": out[2]}
            return out

        assigner.forward = record
    return seen


def _score_grads(criterion, preds, batch):
    for branch in BRANCHES:
        preds[branch]["scores"].grad = None
    criterion(preds, batch)[0].sum().backward(retain_graph=True)
    return {branch: preds[branch]["scores"].grad.clone() for branch in BRANCHES}  # (b, nc, a)


def test_without_ignore_rows_the_loss_is_the_librarys_to_the_bit(head):
    import torch

    preds = _preds(head)
    batch = _batch((0, 0, 0.25, 0.25, 0.4, 0.4), (1, 2, 0.6, 0.6, 0.5, 0.3))
    library, ours = head.init_criterion(), ignore_criterion(head)
    for criterion in (library, ours):
        criterion.update()
    expected, expected_items = library(preds, batch)
    loss, items = ours(preds, batch)
    assert torch.equal(loss, expected)
    assert all(torch.equal(items[k], expected_items[k]) for k in expected_items)


def test_an_ignore_box_over_empty_ground_stops_the_gradient_of_its_class_only(head):
    preds = _preds(head)
    real = [(0, 0, 0.2, 0.2, 0.3, 0.3), (1, 1, 0.5, 0.5, 0.4, 0.4)]
    ignore = (0, 1 + NC, 0.75, 0.75, 0.5, 0.5)  # picture 0, class 1, the pixels 32..64
    ours = ignore_criterion(head)
    seen = _spy_on_assigner(ours)
    grads = _score_grads(ours, preds, _batch(*real, ignore))
    inside = _inside(32, 32, 64, 64)
    assert inside.sum() == 16 + 4 + 1
    for branch in BRANCHES:
        grad = grads[branch]
        assert (grad[0, 1, inside] == 0).all()
        assert (grad[0, 1, ~inside] != 0).all()
        assert (grad[0, 0, inside] != 0).all() and (grad[0, 2, inside] != 0).all()
        assert (grad[1, 1, inside] != 0).all()  # the other picture has no such box
        assert sorted(seen[branch]["labels"].flatten().tolist()) == [0, 1]  # real rows only
        assert getattr(ours, branch).ignore_rows == 1


def test_a_real_box_inside_an_ignore_box_of_its_class_is_still_learned(head):
    import torch

    preds = _preds(head)
    real = (0, 1, 0.5, 0.5, 0.4, 0.4)
    library, ours = head.init_criterion(), ignore_criterion(head)
    seen = _spy_on_assigner(ours)
    expected = _score_grads(library, preds, _batch(real))
    grads = _score_grads(ours, preds, _batch(real, (0, 1 + NC, 0.5, 0.5, 1, 1)))
    for branch in BRANCHES:
        positive = seen[branch]["scores"][0, :, 1] > 0
        assert positive.any() and not positive.all()
        # picture 0, class 1: the positives keep the library's gradient, every other anchor none
        expected[branch][0, 1, ~positive] = 0
        assert torch.equal(grads[branch], expected[branch])
        assert (grads[branch][0, 1, positive] != 0).all()


def test_a_picture_with_ignore_rows_and_no_box_is_scored(head):
    preds = _preds(head)
    grads = _score_grads(ignore_criterion(head), preds, _batch((0, NC, 0.5, 0.5, 1, 1)))
    for branch in BRANCHES:
        assert (grads[branch][0, 0] == 0).all() and (grads[branch][0, 1:] != 0).all()


# ---- the trainer, in short real runs on the processor ----------------------------------------


class _Stopped(Exception):
    pass


def _dataset(root):
    import cv2

    rng = np.random.default_rng(0)
    for split, count in (("train", 4), ("val", 2)):
        for folder in ("images", "labels", "ignore"):
            (root / folder / split).mkdir(parents=True)
        for i in range(count):
            image = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "images" / split / f"{split}{i}.jpg"), image)
            (root / "labels" / split / f"{split}{i}.txt").write_text(f"{i % NC} 0.5 0.5 0.4 0.4\n")
    # More rows than the library's max_det of 300: were they counted as objects, it would rise.
    (root / "ignore" / "train" / "train0.txt").write_text("2 0.5 0.5 1 1\n" * 301)
    (root / "ignore" / "train" / "train1.txt").write_text("0 0.25 0.25 0.5 0.5\n")
    names = "".join(f"  {i}: c{i}\n" for i in range(NC))
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n{names}"
    )
    return root / "data.yaml"


@pytest.fixture(scope="module")
def stopped_run(tmp_path_factory):
    """A run of three rounds, stopped by an error after the first."""
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.detect import train as detect_train

    root = tmp_path_factory.mktemp("run")
    plotted, at_save = [], {}

    def plot_labels(boxes, cls, **kwargs):
        plotted.append(int(cls.max()))

    def plot_images(labels, **kwargs):
        plotted.append(int(labels["cls"].max()))
        return types.SimpleNamespace(join=lambda: None)

    def stop(trainer):
        at_save["ignore_rows"] = trainer.model.criterion.one2one.ignore_rows
        at_save["max_det"] = trainer.args.max_det
        # what the library does to recover from a NaN
        trainer._load_checkpoint_state(torch.load(trainer.last, weights_only=False))
        at_save["ema_criterion"] = getattr(trainer.ema.ema, "criterion", None)
        raise _Stopped

    model = YOLO("yolo26n.yaml")
    model.add_callback("on_model_save", stop)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(detect_train, "plot_labels", plot_labels)
        patch.setattr(detect_train, "plot_images", plot_images)
        with pytest.raises(_Stopped):
            model.train(
                trainer=ignore_trainer(DetectionTrainer),
                data=str(_dataset(root)),
                epochs=3,
                imgsz=64,
                batch=2,
                device="cpu",
                workers=0,
                close_mosaic=0,
                amp=False,
                cls_pw=0.5,
                save_period=1,
                project=str(root / "runs"),
                name="run",
            )
    return types.SimpleNamespace(root=root, weights=model.trainer.wdir, plotted=plotted, **at_save)


def test_the_trainer_trains_with_the_rows_and_shows_the_rest_of_the_library_none(stopped_run):
    from ultralytics.data.utils import load_dataset_cache_file

    assert stopped_run.ignore_rows > 0
    assert stopped_run.max_det == 300
    assert stopped_run.plotted and max(stopped_run.plotted) < NC
    assert stopped_run.ema_criterion is None
    cache = load_dataset_cache_file(stopped_run.root / "labels" / "train.cache")
    assert all((label["cls"] < NC).all() for label in cache["labels"])


def test_the_checkpoints_hold_nothing_of_ours(stopped_run):
    paths = sorted(stopped_run.weights.glob("*.pt"))
    assert {p.name for p in paths} == {"last.pt", "best.pt", "epoch0.pt"}
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            content = b"".join(archive.read(name) for name in archive.namelist())
        assert b"workshop" not in content and b"ignore_bands" not in content
    load = (
        "import sys\n"
        "sys.modules['workshop'] = None  # any import of it fails\n"
        "from ultralytics import YOLO\n"
        "for path in sys.argv[1:]:\n"
        "    assert YOLO(path).model is not None\n"
    )
    subprocess.run([sys.executable, "-c", load, *map(str, paths)], cwd=stopped_run.root, check=True)


def test_a_resumed_run_has_the_loss_again_and_the_faded_branch_weights(stopped_run):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    seen = []

    def look(trainer):
        criterion = trainer.model.criterion
        seen.append(
            (criterion.updates, criterion.o2m, criterion.o2o, criterion.one2one.ignore_rows)
        )

    model = YOLO(str(stopped_run.weights / "last.pt"))
    model.add_callback("on_train_start", look)
    model.add_callback("on_train_end", look)
    model.train(resume=True, trainer=ignore_trainer(DetectionTrainer))
    (start, end) = seen
    # round 2 of 3 runs on the weights the library fades to after one round, 0.8 -> 0.1
    assert start[:3] == pytest.approx((1, 0.45, 0.55))
    assert end[:3] == pytest.approx((3, 0.1, 0.9))
    assert end[3] > 0
