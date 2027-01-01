"""``workshop.train_detector``: which head is scored, the training flags and the ignore files.

The chip runs the detector's one-to-one head, while the library's default validates, chooses
``best.pt`` and stops early on the one-to-many head. A fake ``ultralytics`` records what the
script asks of the library; ``workshop.ignore_bands`` and torch are stand-ins too.
"""

from __future__ import annotations

import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from workshop import train_detector as td
from workshop.classes import NAMES

#: A few class names of the Objects365 start weights, as their checkpoint spells them.
OBJECTS365 = dict(
    enumerate(
        [
            "person",
            "sneakers",
            "chair",
            "potted plant",
            "trash bin/can",
            "barrel/bucket",
            "toy",
            "bed",
            "wild bird",
            "traffic sign",
            "dog",
            "soccer",
            "shovel",
        ]
    )
)


class Library:
    """What the script asked of the library: the models it loaded, trained and validated."""

    def __init__(self):
        self.names = dict(OBJECTS365)  # of the start weights
        self.trains: list[dict] = []
        self.vals: list[dict] = []


@pytest.fixture
def library(monkeypatch):
    lib = Library()

    class DetectionTrainer:
        pass

    class YOLO:
        def __init__(self, weights):
            self.weights = weights
            self.model = types.SimpleNamespace(names=dict(lib.names))

        def train(self, **kw):
            lib.trains.append(kw | {"names": dict(self.model.names)})
            run = (
                Path(self.weights).parents[1]
                if kw.get("resume")
                else Path(kw["project"], kw["name"])
            )
            (run / "weights").mkdir(parents=True, exist_ok=True)
            (run / "weights" / "best.pt").write_bytes(b"w")

        def val(self, **kw):
            lib.vals.append(kw)
            empty = np.array([])
            box = types.SimpleNamespace(ap_class_index=empty, ap50=empty, r=empty, p=empty)
            return types.SimpleNamespace(box=box, names=dict(enumerate(NAMES)))

    def save(payload, path):
        Path(path).write_bytes(pickle.dumps(payload))

    def ignore_trainer(base):
        class IgnoreTrainer(base):
            pass

        return IgnoreTrainer

    modules = {
        "ultralytics": {"YOLO": YOLO},
        "ultralytics.models.yolo.detect": {"DetectionTrainer": DetectionTrainer},
        "workshop.ignore_bands": {"ignore_trainer": ignore_trainer},
        "torch": {"save": save, "load": lambda path, **_: pickle.loads(Path(path).read_bytes())},
    }
    for name, members in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        td, "export_hailo_onnx", lambda best, device=None: Path(best).with_suffix(".onnx")
    )
    return lib


def photos(root: Path, *, ignore: bool = False, n: int = 40) -> Path:
    """A flat real source; with ``ignore``, every photo has an ignore file."""
    for sub in ("images", "labels", "ignore") if ignore else ("images", "labels"):
        (root / sub).mkdir(parents=True)
    for i in range(n):
        (root / "images" / f"f{i:03d}.jpg").write_bytes(b"x")
        (root / "labels" / f"f{i:03d}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        if ignore:
            (root / "ignore" / f"f{i:03d}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    return root


def train(monkeypatch, tmp_path, *extra, data: Path | None = None) -> Path:
    """``train_detector.main`` with the tag ``t``; returns the run folder."""
    data = data or tmp_path / "data"
    if not data.exists():
        photos(data)
    out_root = tmp_path / "models"
    argv = ["train", "--real", str(data), "--tag", "t", "--epochs", "5"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out-root", str(out_root), *extra])
    td.main()
    return out_root / "yolo26s_t"


def read(run: Path, name: str) -> dict:
    return json.loads((run / name).read_text(encoding="utf-8"))


def interrupted(run: Path, *, forget: tuple[str, ...] = ()) -> None:
    """Make a finished run one that stopped after two rounds; ``forget`` drops recipe keys."""
    for name in ("training_complete.json", "run_manifest.json"):
        (run / name).unlink()
    sys.modules["torch"].save({"epoch": 1, "optimizer": {"state": {}}}, run / "weights" / "last.pt")
    recipe = read(run, "run_recipe.json")
    for key in forget:
        del recipe[key]
    (run / "run_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")


def trainer_names(library: Library) -> list[str]:
    return [call["trainer"].__name__ for call in library.trains]


# ---- the head that is scored ----------------------------------------------------------------


def test_training_and_the_final_validation_score_the_one_to_one_head(
    monkeypatch, tmp_path, library
):
    run = train(monkeypatch, tmp_path)

    assert library.trains[0]["nms"] is False and library.vals[0]["nms"] is False
    assert read(run, "run_recipe.json")["nms"] is False
    assert read(run, "run_manifest.json")["head"] == "one-to-one"


def test_an_old_run_resumes_and_is_validated_on_the_head_it_was_trained_with(
    monkeypatch, tmp_path, library
):
    run = train(monkeypatch, tmp_path)
    interrupted(run, forget=("nms", "hyp", "start_names", "ignore_bands"))

    train(monkeypatch, tmp_path, "--resume")

    resumed = library.trains[1]
    assert resumed["resume"] is True and "nms" not in resumed  # the checkpoint keeps its head
    assert "nms" not in library.vals[1]
    assert read(run, "run_manifest.json")["head"] == "one-to-many"


def test_a_resumed_run_of_the_one_to_one_head_is_validated_on_it(monkeypatch, tmp_path, library):
    run = train(monkeypatch, tmp_path)
    interrupted(run)

    train(monkeypatch, tmp_path, "--resume")

    assert library.vals[1]["nms"] is False
    assert read(run, "run_manifest.json")["head"] == "one-to-one"


# ---- --save-period and --hyp ----------------------------------------------------------------


@pytest.mark.parametrize(("flags", "period"), [((), 10), (("--save-period", "0"), -1)])
def test_every_tenth_round_is_kept_unless_switched_off(
    monkeypatch, tmp_path, library, flags, period
):
    train(monkeypatch, tmp_path, *flags)

    assert library.trains[0]["save_period"] == period  # the library keeps none below 1


def test_settings_reach_the_library_typed_and_are_written_down(monkeypatch, tmp_path, library):
    given = ["lr0=5e-4", "cos_lr=true", "scale=[0.5, 2.0]", "optimizer=SGD", "freeze=11"]
    typed = {
        "lr0": 0.0005,
        "cos_lr": True,
        "scale": [0.5, 2.0],
        "optimizer": "SGD",
        "freeze": 11,
    }

    run = train(monkeypatch, tmp_path, *(word for item in given for word in ("--hyp", item)))

    assert {key: library.trains[0][key] for key in typed} == typed
    assert read(run, "run_recipe.json")["hyp"] == typed
    assert read(run, "run_manifest.json")["hyper"]["hyp"] == typed


@pytest.mark.parametrize(
    "setting",
    ["lr=0.1", "imgsz=960", "nms=true", "data=x.yaml", "save_period=1", "lr0", "lr0=", "scale=[1,"],
)
def test_an_unknown_or_script_owned_setting_is_refused_with_the_allowed_ones(
    monkeypatch, tmp_path, library, capsys, setting
):
    with pytest.raises(SystemExit) as stop:
        train(monkeypatch, tmp_path, "--hyp", setting)

    assert stop.value.code == 2 and library.trains == []
    assert "KEY one of lr0, lrf" in " ".join(capsys.readouterr().err.split())


@pytest.mark.parametrize(
    ("flags", "warned"),
    [(("--hyp", "lr0=0.001"), True), (("--hyp", "lr0=0.001", "--hyp", "optimizer=SGD"), False)],
)
def test_a_learning_rate_the_library_would_ignore_is_warned_about(
    monkeypatch, tmp_path, library, capsys, flags, warned
):
    train(monkeypatch, tmp_path, *flags)

    assert ("ignores lr0" in capsys.readouterr().out) is warned


def test_a_resume_with_other_settings_is_refused(monkeypatch, tmp_path, library):
    run = train(monkeypatch, tmp_path, "--hyp", "lr0=0.001")
    interrupted(run)

    for other in ((), ("--hyp", "lr0=0.002")):
        with pytest.raises(SystemExit, match="hyp"):
            train(monkeypatch, tmp_path, "--resume", *other)
    train(monkeypatch, tmp_path, "--resume", "--hyp", "lr0=0.001")

    assert len(library.trains) == 2


# ---- --start-names objects365 ---------------------------------------------------------------


def test_the_start_weights_classes_get_our_names_and_their_bed_loses_its_own(
    monkeypatch, tmp_path, library
):
    run = train(monkeypatch, tmp_path, "--start-names", "objects365")

    names = library.trains[0]["names"]
    assert {theirs: names[i] for i, theirs in OBJECTS365.items() if names[i] in NAMES} == {
        "person": "person",
        "toy": "toy",
        "chair": "furniture",
        "potted plant": "planter",
        "trash bin/can": "bin",
        "barrel/bucket": "bucket",
        "wild bird": "wildlife",
        "traffic sign": "sign",
        "dog": "pet",
        "soccer": "ball",
        "shovel": "tool",
    }
    assert "bed" not in names.values()  # theirs is furniture, ours a flower bed
    assert library.trains[0]["cls_remap"] is True
    for record in ("run_recipe.json", "run_manifest.json"):
        assert read(run, record)["start_names"] == td.OBJECTS365_TO_YARD


def test_without_the_flag_the_start_weights_keep_their_names(monkeypatch, tmp_path, library):
    run = train(monkeypatch, tmp_path)

    assert library.trains[0]["names"] == OBJECTS365
    assert read(run, "run_manifest.json")["start_names"] is None


def test_start_weights_without_a_mapped_class_stop_the_run_before_it_stages(
    monkeypatch, tmp_path, library
):
    library.names = {0: "person", 1: "dog", 2: "bed"}  # COCO has no wild bird

    with pytest.raises(SystemExit, match="no class 'wild bird'"):
        train(monkeypatch, tmp_path, "--start-names", "objects365")

    assert library.trains == [] and not (tmp_path / "models" / "yolo26s_t" / "dataset").exists()


# ---- ignore files ----------------------------------------------------------------------------


@pytest.mark.parametrize("link", [False, True])
def test_ignore_files_are_staged_under_the_names_and_splits_of_their_labels(tmp_path, link):
    flat = photos(tmp_path / "flat", ignore=True)
    (flat / "ignore" / "f001.txt").unlink()
    split = tmp_path / "split"
    for side in ("train", "val"):
        for sub in ("images", "labels", "ignore"):
            (split / sub / side).mkdir(parents=True)
        (split / "images" / side / f"{side}.jpg").write_bytes(b"x")
        (split / "labels" / side / f"{side}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        (split / "ignore" / side / f"{side}.txt").write_text(f"2 0.5 0.5 0.1 0.1 {side}\n")
    without = photos(tmp_path / "without", n=10)
    out = tmp_path / "ds"

    stats = td.stage_dataset(out, [(flat, True), (split, True), (without, True)], link=link)

    assert [stats["per_source"][str(s)]["ignore"] for s in (flat, split, without)] == [39, 2, 0]
    assert stats["ignore"] == 41
    for side in ("train", "val"):
        labels = {p.name for p in (out / "labels" / side).iterdir()}
        staged = {p.name for p in (out / "ignore" / side).iterdir()}
        assert staged == {n for n in labels if not n.startswith("s2_") and n != "s0_f001.txt"}
        source = split / "ignore" / side / f"{side}.txt"
        copy = out / "ignore" / side / f"s1_{side}.txt"
        assert copy.read_text() == source.read_text()
        assert copy.samefile(source) is link


@pytest.mark.parametrize(
    ("mode", "ignore", "used"),
    [
        ("auto", True, True),
        ("auto", False, False),
        ("on", True, True),
        ("off", True, False),
    ],
)
def test_the_trainer_applies_ignore_files_as_the_flag_says(
    monkeypatch, tmp_path, library, mode, ignore, used
):
    data = photos(tmp_path / "data", ignore=ignore)

    run = train(monkeypatch, tmp_path, "--ignore-bands", mode, data=data)

    ((trainer,),) = [(call["trainer"],) for call in library.trains]
    assert trainer.__name__ == ("IgnoreTrainer" if used else "YardTrainer")
    assert "YardTrainer" in [base.__name__ for base in trainer.__mro__]  # best.pt still by us
    assert read(run, "run_recipe.json")["ignore_bands"] is used
    assert read(run, "run_manifest.json")["ignore_bands"] is used


def test_ignore_bands_on_without_any_ignore_file_does_not_train(monkeypatch, tmp_path, library):
    with pytest.raises(SystemExit, match="no source has an ignore/ file"):
        train(monkeypatch, tmp_path, "--ignore-bands", "on")

    assert library.trains == []


def test_a_resume_uses_the_trainer_of_the_recorded_run(monkeypatch, tmp_path, library):
    data = photos(tmp_path / "data", ignore=True)
    run = train(monkeypatch, tmp_path, data=data)
    interrupted(run)

    with pytest.raises(SystemExit, match="--ignore-bands off"):
        train(monkeypatch, tmp_path, "--resume", "--ignore-bands", "off", data=data)
    train(monkeypatch, tmp_path, "--resume", data=data)

    assert trainer_names(library) == ["IgnoreTrainer", "IgnoreTrainer"]


def test_a_changed_ignore_file_stops_a_resume(monkeypatch, tmp_path, library):
    run = train(monkeypatch, tmp_path, data=photos(tmp_path / "data", ignore=True))
    interrupted(run)
    next((run / "dataset" / "ignore" / "train").iterdir()).write_text("")

    with pytest.raises(SystemExit, match="staged dataset changed"):
        train(monkeypatch, tmp_path, "--resume")
