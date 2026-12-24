"""``workshop/build_yard_dataset.py``: one set, one manifest, and no silent empty class.

The rules that matter are the trainer's own: the md5 split for flat real captures, SDG frames
never in val, and a class with no sample refused by name instead of trained to a class that is
never predicted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from workshop.build_yard_dataset import build, label_set_digest, names_from
from workshop.train_detector import _split_of

TINY_CLASSES = "tiny_yard_classes"


@pytest.fixture
def tiny_module(tmp_path: Path, monkeypatch):
    """A two-class stand-in for ``workshop.classes`` (26 names need 26 classes of samples)."""
    (tmp_path / f"{TINY_CLASSES}.py").write_text('NAMES = ["person", "trash"]\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return TINY_CLASSES


def make_source(root: Path, files: dict[str, str]) -> Path:
    """A flat YOLO source: ``files`` maps an image name to its label text."""
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    for name, label in files.items():
        (root / "images" / name).write_bytes(b"jpeg-bytes")
        (root / "labels" / f"{Path(name).stem}.txt").write_text(label, encoding="utf-8")
    return root


def test_a_real_and_an_sdg_source_become_one_set(tmp_path: Path, tiny_module):
    real = make_source(
        tmp_path / "real",
        {"a.jpg": "0 0.5 0.5 0.1 0.1\n", "b.jpg": "1 0.4 0.4 0.2 0.2\n"},
    )
    sdg = make_source(tmp_path / "sdg", {"000000.jpg": "1 0.3 0.3 0.1 0.1\n"})
    out = tmp_path / "yard"

    manifest = build([real], [sdg], out, classes_from=tiny_module)

    yaml_text = (out / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 2" in yaml_text
    assert "  0: person" in yaml_text and "  1: trash" in yaml_text
    assert (out / "manifest.json").is_file()
    assert json.loads((out / "manifest.json").read_text()) == manifest

    # The split is the trainer's own rule, so the two cannot disagree.
    expected_val = sum(1 for name in ("a.jpg", "b.jpg") if not _split_of(name))
    assert manifest["split"]["val"] == expected_val
    assert manifest["split"]["train"] == 3 - expected_val  # both real images + the SDG frame

    # SDG frames never validate: they carry the s1_ prefix the stager gives the second source.
    for image in (out / "images" / "val").glob("s1_*"):
        raise AssertionError(f"SDG frame in val: {image}")

    per_class = {entry["name"]: entry["instances"] for entry in manifest["per_class"]}
    assert per_class == {"person": 1, "trash": 2}
    assert [entry["class"] for entry in manifest["per_class"]] == [0, 1]


def test_the_manifest_records_where_every_image_came_from(tmp_path: Path, tiny_module):
    real = make_source(tmp_path / "real", {"a.jpg": "0 0.5 0.5 0.1 0.1\n"})
    sdg = make_source(tmp_path / "sdg", {"000000.jpg": "1 0.3 0.3 0.1 0.1\n"})
    manifest = build([real], [sdg], tmp_path / "yard", classes_from=tiny_module)

    assert [source["real"] for source in manifest["sources"]] == [True, False]
    assert [source["path"] for source in manifest["sources"]] == [str(real), str(sdg)]
    for source in manifest["sources"]:
        assert len(source["label_set_sha256"]) == 64
    assert manifest["sources"][1]["val"] == 0
    assert manifest["classes_without_samples"] == []
    assert "md5" in manifest["split_rule"]


def test_a_class_with_no_sample_is_refused_by_name(tmp_path: Path, tiny_module, capsys):
    real = make_source(tmp_path / "real", {"a.jpg": "0 0.5 0.5 0.1 0.1\n"})
    with pytest.raises(SystemExit) as caught:
        build([real], [], tmp_path / "yard", classes_from=tiny_module)
    # Exit 2 is the plan's contract: a set that cannot be built, distinct from a bad argument.
    assert caught.value.code == 2
    printed = capsys.readouterr()
    assert "trash" in printed.err and "no instance" in printed.err
    assert printed.out == ""


def test_allow_missing_records_the_gap_instead(tmp_path: Path, tiny_module):
    real = make_source(tmp_path / "real", {"a.jpg": "0 0.5 0.5 0.1 0.1\n"})
    manifest = build([real], [], tmp_path / "yard", classes_from=tiny_module, allow_missing=True)
    assert manifest["classes_without_samples"] == ["trash"]


def test_a_missing_source_directory_is_named(tmp_path: Path, tiny_module):
    with pytest.raises(SystemExit, match="not a directory"):
        build([tmp_path / "absent"], [], tmp_path / "yard", classes_from=tiny_module)


def test_no_sources_is_an_error(tmp_path: Path, tiny_module):
    with pytest.raises(SystemExit, match="nothing to build"):
        build([], [], tmp_path / "yard", classes_from=tiny_module)


def test_the_label_digest_tracks_the_labels(tmp_path: Path):
    source = make_source(tmp_path / "real", {"a.jpg": "0 0.5 0.5 0.1 0.1\n"})
    first = label_set_digest(source)
    assert first == label_set_digest(source)  # stable
    (source / "labels" / "a.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert label_set_digest(source) != first


def test_the_shipped_class_set_has_the_two_appended_classes():
    """``workshop.classes`` is the default source; ids are append-only."""
    names = names_from("workshop.classes")
    # ids 24 and 25 stay where they were; later classes are appended after them.
    assert names[24:26] == ["trash", "stump"]
    assert len(names) >= 26
