"""The resume contract: the recipe pins a run, the receipt proves completion, and only the same
tag's incomplete optimizer-carrying checkpoint may be resumed."""

from __future__ import annotations

import json
import pickle
import sys
import types
from types import SimpleNamespace

import pytest

from workshop import train_detector as td
from workshop.train_detector import (
    recipe_mismatch,
    resume_checkpoint,
    staged_digest,
    write_receipt,
)


@pytest.fixture
def store(monkeypatch):
    """Pickle-backed stand-in for torch.

    ``resume_checkpoint`` imports torch lazily and calls ``torch.load`` on a checkpoint that must
    exist on disk. CI's sim environment has no torch, and these tests are about the resume contract
    rather than about torch, so the stub serialises through pickle: the checkpoint is a real file,
    ``load`` returns the real payload, and monkeypatch scopes the stub to the test.
    """
    module = types.ModuleType("torch")

    def save(payload, path):
        with open(path, "wb") as handle:
            pickle.dump(payload, handle)

    def load(path, **_):
        with open(path, "rb") as handle:
            return pickle.load(handle)

    module.save = save
    module.load = load
    monkeypatch.setitem(sys.modules, "torch", module)
    return module


def _args(**extra):
    values = {
        "tag": "yard3_x_a",
        "epochs": 40,
        "imgsz": 640,
        "batch": 32,
        "seed": 1,
        "patience": 12,
        "save_period": 10,
        "hyp": {},
        "ignore_bands": "auto",
    }
    values.update(extra)
    return SimpleNamespace(**values)


def _recipe(run_dir, **extra):
    recipe = {
        "tag": "yard3_x_a",
        "target": str(run_dir),
        "epochs": 40,
        "imgsz": 640,
        "batch": 32,
        "seed": 1,
        "patience": 12,
    }
    recipe.update(extra)
    return recipe


def test_a_matching_recipe_has_no_problems(tmp_path):
    assert recipe_mismatch(_recipe(tmp_path), _args(), tmp_path, 12) == []


def test_any_recipe_change_is_named(tmp_path):
    problems = recipe_mismatch(_recipe(tmp_path, seed=11, epochs=20), _args(), tmp_path, 12)
    assert any("seed" in problem for problem in problems)
    assert any("epochs" in problem for problem in problems)
    assert recipe_mismatch(_recipe(tmp_path), _args(), tmp_path, 50) == ["patience 12 != 50"]


def test_staged_digest_is_stable_and_changes_with_the_data(tmp_path):
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "images" / "train" / "a.jpg").write_bytes(b"a")
    (tmp_path / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    first = staged_digest(tmp_path)
    assert staged_digest(tmp_path) == first
    (tmp_path / "images" / "train" / "b.jpg").write_bytes(b"b")
    assert staged_digest(tmp_path) != first


def test_a_receipt_names_the_epoch_limit_or_an_early_stop(tmp_path):
    (tmp_path / "results.csv").write_text("epoch,loss\n1,1.0\n40,0.5\n")
    receipt = write_receipt(tmp_path, "t", 40)
    assert receipt["final_epoch"] == 40
    assert receipt["completed"] == "epoch_limit"

    (tmp_path / "results.csv").write_text("epoch,loss\n1,1.0\n11,0.5\n")
    receipt = write_receipt(tmp_path, "t", 40)
    assert receipt["final_epoch"] == 11
    assert receipt["completed"] == "early_stop"


def _checkpoint(tmp_path, store, *, epoch, optimizer=True):
    path = tmp_path / "weights" / "last.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    store.save(
        {"epoch": epoch, "optimizer": {"state": {}} if optimizer else None},
        path,
    )


def test_an_interrupted_optimizer_carrying_checkpoint_is_resumed(tmp_path, store):
    _checkpoint(tmp_path, store, epoch=9)  # ten epochs done of forty
    (tmp_path / "results.csv").write_text("epoch,loss\n1,1.0\n10,0.9\n")
    assert resume_checkpoint(_args(), tmp_path).name == "last.pt"


def test_a_resumed_training_chooses_the_best_round_by_the_same_rule(tmp_path, store, monkeypatch):
    """The checkpoint carries the best score so far. Under the library's own rule, whose numbers are
    smaller, no later round could beat it."""
    _checkpoint(tmp_path, store, epoch=9)
    (tmp_path / "results.csv").write_text("epoch,loss\n1,1.0\n10,0.9\n")
    (tmp_path / "dataset").mkdir()
    recipe = _recipe(tmp_path, dataset={"digest": staged_digest(tmp_path / "dataset"), "stats": {}})
    (tmp_path / "run_recipe.json").write_text(json.dumps(recipe))
    calls = []

    class DetectionTrainer:
        pass

    class YOLO:
        def __init__(self, weights):
            self.weights = weights

        def train(self, **kw):
            calls.append((self.weights, kw))
            (tmp_path / "weights" / "best.pt").write_bytes(b"w")

    fake, detect = types.ModuleType("ultralytics"), types.ModuleType("detect")
    fake.YOLO, detect.DetectionTrainer = YOLO, DetectionTrainer
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.setitem(sys.modules, "ultralytics.models.yolo.detect", detect)
    monkeypatch.setattr(td, "_finalize", lambda *_: None)

    td._resume(_args(model=None), tmp_path, tmp_path / "dataset", 12, False)

    ((weights, kw),) = calls
    assert weights == str(tmp_path / "weights" / "last.pt") and kw["resume"] is True
    assert issubclass(kw["trainer"], DetectionTrainer)


def test_a_finished_or_exported_checkpoint_is_never_restarted(tmp_path, store):
    _checkpoint(tmp_path, store, epoch=9, optimizer=False)
    with pytest.raises(SystemExit, match="optimizer"):
        resume_checkpoint(_args(), tmp_path)


def test_a_checkpoint_at_the_target_without_a_receipt_is_inconsistent(tmp_path, store):
    _checkpoint(tmp_path, store, epoch=39)
    (tmp_path / "results.csv").write_text("epoch,loss\n1,1.0\n40,0.5\n")
    with pytest.raises(SystemExit, match="without a training_complete"):
        resume_checkpoint(_args(), tmp_path)


def test_a_results_file_ahead_of_the_checkpoint_is_inconsistent(tmp_path, store):
    _checkpoint(tmp_path, store, epoch=4)
    (tmp_path / "results.csv").write_text("epoch,loss\n1,1.0\n9,0.7\n")
    with pytest.raises(SystemExit, match="inconsistent"):
        resume_checkpoint(_args(), tmp_path)
