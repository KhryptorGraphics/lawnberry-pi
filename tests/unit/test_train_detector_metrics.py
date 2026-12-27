"""``workshop.train_detector.per_class_metrics``: Ultralytics' per-class arrays are compact.

Ultralytics' ``DetMetrics.box`` keeps ``ap50`` / ``r`` / ``p`` only for the classes that occur in
the validation set, in ``ap_class_index`` order. The training script used to index them by class
id and to read a ``recall`` attribute that does not exist, so every class reported ``recall=None``
("no samples") and, once a class was missing from validation, every later class got the wrong name.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from workshop.classes import NAMES
from workshop.train_detector import per_class_metrics, round_score, yard_trainer


def _box(index: list[int], ap50: list[float], r: list[float], p: list[float]) -> SimpleNamespace:
    return SimpleNamespace(
        ap_class_index=np.array(index),
        ap50=np.array(ap50),
        r=np.array(r),
        p=np.array(p),
    )


def test_absent_classes_do_not_shift_names():
    # val contains person (0), wildlife (2) and toy (5); pet (1), hose (3) and sprinkler (4) absent.
    box = _box([0, 2, 5], [0.9, 0.5, 0.2], [0.99, 0.6, 0.3], [0.95, 0.7, 0.4])

    got = per_class_metrics(box, dict(enumerate(NAMES)))

    assert set(got) == {"person", "wildlife", "toy"}
    assert got["person"] == {"ap50": pytest.approx(0.9), "recall": 0.99, "precision": 0.95}
    assert got["wildlife"]["recall"] == pytest.approx(0.6)
    assert got["toy"]["ap50"] == pytest.approx(0.2)


def test_recall_is_reported_not_none():
    box = _box([3], [0.4], [0.75], [0.5])

    assert per_class_metrics(box, dict(enumerate(NAMES)))["hose"]["recall"] == pytest.approx(0.75)


def test_names_may_be_a_list_and_unknown_ids_fall_back():
    box = _box([1, len(NAMES)], [0.1, 0.2], [0.3, 0.4], [0.5, 0.6])

    got = per_class_metrics(box, list(NAMES))

    assert list(got) == ["pet", str(len(NAMES))]


def test_empty_validation_set_gives_no_classes():
    assert per_class_metrics(_box([], [], [], []), dict(enumerate(NAMES))) == {}


WIRE = NAMES.index("wire")


def _boxes(**few: int) -> list[int]:
    return [few.get(name, 500) for name in NAMES]


def test_a_round_that_has_learned_cords_beats_one_that_is_a_little_better_at_all_the_rest():
    before = {i: 0.33 for i in range(len(NAMES))} | {WIRE: 0.0}
    after = {i: 0.32 for i in range(len(NAMES))} | {WIRE: 0.4}

    old, new = (sum(ap.values()) / len(ap) for ap in (before, after))

    assert old > new  # the library's own rule would keep the round that sees no cord
    assert round_score(after, _boxes(), new) > round_score(before, _boxes(), old) + 0.02


def test_everything_else_counts_as_well():
    ap = {i: 0.3 for i in range(len(NAMES))}
    worse = ap | {i: 0.1 for i in range(len(NAMES)) if NAMES[i] in ("rock", "tree", "furniture")}

    assert round_score(ap, _boxes(), 0.3) == pytest.approx(0.3)
    assert round_score(worse, _boxes(), 0.29) < 0.3


@pytest.mark.parametrize("name", ["wire", "hose"])
def test_the_precision_of_a_class_with_a_handful_of_boxes_is_chance(name):
    ap = {i: 0.3 for i in range(len(NAMES))}

    lucky = round_score(ap | {NAMES.index(name): 1.0}, _boxes(**{name: 4}), 0.31)

    assert lucky == round_score(ap | {NAMES.index(name): 0.0}, _boxes(**{name: 4}), 0.29)


def test_without_any_class_the_mower_stops_for_the_librarys_rule_holds():
    rock = NAMES.index("rock")

    assert round_score({rock: 0.7}, _boxes(), 0.42) == 0.42
    assert round_score({0: 0.7}, _boxes(person=3), 0.42) == 0.42


def test_the_trainer_keeps_the_best_round_by_this_score(monkeypatch):
    """The library's ``validate`` first books its own rule; that must not survive in the trainer."""
    rounds = [  # the library's fitness, and the precision of person and cord
        (0.33, {0: 0.5, WIRE: 0.0}),
        (0.32, {0: 0.5, WIRE: 0.4}),
        (0.34, {0: 0.5, WIRE: 0.1}),
        None,  # a round without validation
    ]

    class DetectionTrainer:
        best_fitness = None

        def validate(self):
            if (now := rounds.pop(0)) is None:
                return None, None
            fitness, ap = now
            self.best_fitness = max(self.best_fitness or 0.0, fitness)
            box = SimpleNamespace(ap_class_index=np.array(list(ap)), ap=np.array(list(ap.values())))
            self.validator = SimpleNamespace(
                metrics=SimpleNamespace(box=box, nt_per_class=np.array(_boxes()))
            )
            return {"metrics/mAP50-95(B)": fitness}, fitness

    detect = ModuleType("ultralytics.models.yolo.detect")
    detect.DetectionTrainer = DetectionTrainer
    monkeypatch.setitem(sys.modules, "ultralytics.models.yolo.detect", detect)
    trainer = yard_trainer()()

    seen = [(trainer.validate()[1], trainer.best_fitness) for _ in range(3)]

    assert seen == [
        (pytest.approx(0.25), pytest.approx(0.25)),
        (pytest.approx(0.45), pytest.approx(0.45)),
        (pytest.approx(0.30), pytest.approx(0.45)),
    ]
    assert trainer.validate() == (None, None) and trainer.best_fitness == pytest.approx(0.45)
