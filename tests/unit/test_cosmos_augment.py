"""``workshop/cosmos_augment.py``: gated, label-preserving, and honest when it cannot run.

The model is behind a Hugging Face licence gate, so the important behaviour today is the
blocked path: exit 0, write nothing, and say why. The copying and the label handling are
tested with an injected renderer, because that is the part that would silently corrupt a
dataset (an augmented frame with a stale or missing label).
"""

from __future__ import annotations

from pathlib import Path

from workshop.cosmos_augment import (
    MODEL_ID,
    frames,
    hf_home,
    label_of,
    main,
    model_cached,
    transfer,
)


def make_source(root: Path, files: dict[str, str]) -> Path:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    for name, label in files.items():
        (root / "images" / name).write_bytes(b"jpeg")
        (root / "labels" / f"{Path(name).stem}.txt").write_text(label, encoding="utf-8")
    return root


class FakeImage:
    def __init__(self, marker: str) -> None:
        self.marker = marker

    def save(self, path: Path, **kwargs: object) -> None:
        Path(path).write_text(self.marker, encoding="utf-8")


def test_a_missing_cache_is_the_gate_and_writes_nothing(tmp_path: Path, capsys):
    source = make_source(tmp_path / "sdg", {"000000.jpg": "0 0.5 0.5 0.1 0.1\n"})
    out = tmp_path / "augmented"
    code = main(["--sdg", str(source), "--out", str(out), "--hf-home", str(tmp_path / "empty")])
    printed = capsys.readouterr()
    assert code == 0, "a blocked augmentation is not a failed run"
    assert f"blocked: HF gate for {MODEL_ID}" in printed.out
    assert not out.exists()


def test_the_cache_is_found_where_huggingface_puts_it(tmp_path: Path):
    assert not model_cached(tmp_path)
    snapshot = f"models--{MODEL_ID.replace('/', '--')}"
    (tmp_path / "hub" / snapshot).mkdir(parents=True)
    assert model_cached(tmp_path)


def test_hf_home_prefers_the_argument_then_the_environment(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "from-env"))
    assert hf_home() == tmp_path / "from-env"
    assert hf_home(str(tmp_path / "explicit")) == tmp_path / "explicit"


def test_transfer_rewrites_images_and_copies_labels(tmp_path: Path):
    source = make_source(
        tmp_path / "sdg",
        {"000000.jpg": "0 0.5 0.5 0.1 0.1\n", "000001.jpg": "1 0.2 0.2 0.3 0.3\n"},
    )
    out = tmp_path / "out"
    seen: list[tuple[str, str]] = []

    def render(path: Path, prompt: str) -> FakeImage:
        seen.append((path.name, prompt))
        return FakeImage(f"augmented {path.name}")

    result = transfer(source, out, render, prompt="a yard")

    assert result["written"] == 2 and result["skipped"] == 0
    assert [name for name, _ in seen] == ["000000.jpg", "000001.jpg"]
    assert {prompt for _, prompt in seen} == {"a yard"}
    assert (out / "images" / "000000.jpg").read_text() == "augmented 000000.jpg"
    # The label is byte-identical: only appearance changed, so the boxes still hold.
    assert (out / "labels" / "000000.txt").read_text() == "0 0.5 0.5 0.1 0.1\n"
    assert (out / "labels" / "000001.txt").read_text() == "1 0.2 0.2 0.3 0.3\n"


def test_an_image_without_a_label_is_skipped_not_augmented(tmp_path: Path):
    source = make_source(tmp_path / "sdg", {"000000.jpg": "0 0.5 0.5 0.1 0.1\n"})
    (source / "images" / "000001.jpg").write_bytes(b"jpeg")  # no label
    rendered: list[str] = []
    result = transfer(
        source, tmp_path / "out", lambda p, prompt: rendered.append(p.name) or FakeImage("x")
    )
    assert result == {"written": 1, "skipped": 1, "out": str(tmp_path / "out")}
    assert rendered == ["000000.jpg"]


def test_limit_stops_a_preview_early(tmp_path: Path):
    source = make_source(
        tmp_path / "sdg",
        {f"{i:06d}.jpg": "0 0.5 0.5 0.1 0.1\n" for i in range(5)},
    )
    result = transfer(source, tmp_path / "out", lambda p, prompt: FakeImage("x"), limit=2)
    assert result["written"] == 2


def test_a_split_layout_keeps_the_split(tmp_path: Path):
    source = tmp_path / "sdg"
    for split in ("train", "val"):
        (source / "images" / split).mkdir(parents=True)
        (source / "labels" / split).mkdir(parents=True)
        (source / "images" / split / "a.jpg").write_bytes(b"jpeg")
        (source / "labels" / split / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    assert [p.parent.name for p in frames(source)] == ["train", "val"]
    transfer(source, tmp_path / "out", lambda p, prompt: FakeImage("x"))
    assert (tmp_path / "out" / "labels" / "val" / "a.txt").is_file()


def test_label_of_finds_both_layouts(tmp_path: Path):
    flat = make_source(tmp_path / "flat", {"a.jpg": "0 0.5 0.5 0.1 0.1\n"})
    assert label_of(flat, flat / "images" / "a.jpg") == flat / "labels" / "a.txt"
    split = tmp_path / "split"
    (split / "images" / "val").mkdir(parents=True)
    (split / "labels" / "val").mkdir(parents=True)
    (split / "images" / "val" / "b.jpg").write_bytes(b"jpeg")
    (split / "labels" / "val" / "b.txt").write_text("", encoding="utf-8")
    assert label_of(split, split / "images" / "val" / "b.jpg") == split / "labels" / "val" / "b.txt"


def test_no_source_is_a_refusal(tmp_path: Path):
    assert main(["--out", str(tmp_path / "out")]) == 2
    assert main(["--sdg", str(tmp_path / "absent"), "--out", str(tmp_path / "out")]) == 2
