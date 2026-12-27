"""``workshop/train_ground.py``: the dataset it gives Ultralytics, and what a second start does."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import yaml

from workshop import train_ground
from yard_perception.ground import CLASSES


@pytest.fixture
def dataset(tmp_path) -> Path:
    """Two photos to train on and one to check on, with a list made on another machine."""
    root = tmp_path / "ground"
    for split, names in {"train": ("a", "b", "unused"), "val": ("c",)}.items():
        (root / "images" / split).mkdir(parents=True)
        (root / "masks" / split).mkdir(parents=True)
        for name in names:
            (root / "images" / split / f"{name}.jpg").write_bytes(b"photo")
            (root / "masks" / split / f"{name}.png").write_bytes(b"mask")
    (root / "lists").mkdir()
    (root / "lists" / "train_recommended.txt").write_text(
        "/elsewhere/ground_v1/images/train/a.jpg\n/elsewhere/ground_v1/images/train/b.jpg\n"
    )
    return root


def test_a_dataset_copied_from_another_machine_is_found_where_it_is(dataset, tmp_path):
    config = yaml.safe_load(train_ground.write_dataset(dataset, tmp_path / "run").read_text())

    assert Path(config["train"]).read_text().split() == [
        f"{dataset}/images/train/a.jpg",
        f"{dataset}/images/train/b.jpg",
    ]
    assert (config["path"], config["val"]) == (str(dataset), "images/val")
    assert list(config["names"].values()) == list(CLASSES)


@pytest.mark.parametrize("lost", ["images/train/b.jpg", "masks/train/a.png", "masks/val/c.png"])
def test_an_incomplete_copy_is_refused(dataset, tmp_path, lost):
    """Ultralytics would train on the rest and mention it in one line of its log."""
    (dataset / lost).unlink()
    with pytest.raises(SystemExit, match=f"1 files are missing, the first is .*{lost}"):
        train_ground.write_dataset(dataset, tmp_path / "run")


@pytest.fixture
def ultralytics(tmp_path, monkeypatch) -> list[tuple[str, dict]]:
    """A stand-in that notes which weights were trained, and how."""
    calls: list[tuple[str, dict]] = []

    class YOLO:
        def __init__(self, weights: str):
            self.weights = weights

        def train(self, **kwargs) -> None:
            calls.append((self.weights, kwargs))

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    monkeypatch.setenv("LB", str(tmp_path))
    return calls


def test_a_new_run_starts_and_one_that_was_cut_off_goes_on(
    dataset, tmp_path, ultralytics, monkeypatch
):
    command = ["--data", str(dataset), "--tag", "t"]
    assert train_ground.main(command) == 0
    last = tmp_path / "data" / "models" / "yolo26s_sem_t" / "weights" / "last.pt"
    last.parent.mkdir()
    last.write_bytes(b"epoch 7")
    monkeypatch.setattr(train_ground, "is_finished", lambda path: path != last)

    assert train_ground.main(command) == 0

    (first, how), again = ultralytics
    assert first == "yolo26s-sem-ade20k.pt" and how["epochs"] == 100
    assert again == (str(last), {"resume": True})


def test_a_finished_run_is_left_as_it_is(dataset, tmp_path, ultralytics, monkeypatch, capsys):
    """Ultralytics, told to resume one, trains a new model on a demo dataset instead."""
    last = tmp_path / "data" / "models" / "yolo26s_sem_t" / "weights" / "last.pt"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"finished")
    checkpoint = {"epoch": -1, "optimizer": None}
    torch = types.SimpleNamespace(load=lambda path, **_: checkpoint)
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert train_ground.main(["--data", str(dataset), "--tag", "t"]) == 0

    assert ultralytics == [] and "trained already" in capsys.readouterr().out
