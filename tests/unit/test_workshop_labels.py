"""W2 labeling helpers: class order, prompts, scores, YOLO conversion, review gate."""

import json
import re

import pytest

from workshop.autolabel import build_prompt, one_per_object, prompt_lookup, prompts, to_yolo
from workshop.classes import HARD_STOP, NAMES
from workshop.review import release_check


def test_hard_stop_classes_first_and_unique():
    assert NAMES[:3] == ["person", "pet", "wildlife"]
    assert HARD_STOP[:3] == ["person", "pet", "wildlife"]
    assert len(set(NAMES)) == len(NAMES)
    # `unknown_obstacle` is the catch-all and its id is frozen at 23: the class list is
    # append-only, so a class added later sits AFTER it and must never be inserted before.
    assert NAMES[23] == "unknown_obstacle"
    assert NAMES[24:26] == ["trash", "stump"]


def test_every_prompt_phrase_maps_to_its_class():
    lk = prompt_lookup()
    assert NAMES[lk["dog"]] == "pet" and NAMES[lk["garden hose"]] == "hose"
    assert NAMES[lk["deer"]] == "wildlife"


def _words(text, return_offsets_mapping):
    """A tokenizer with one token for a word or a full stop, and one for either end."""
    spans = [m.span() for m in re.finditer(r"[\w-]+|\.", text)]
    return {"offset_mapping": [(0, 0), *spans, (0, 0)]}


def test_every_phrase_is_asked_for_within_what_the_model_reads():
    asked = prompts(_words, max_tokens=40)

    assert len(asked) > 1 and all(p.length <= 40 for p in asked)
    found = {}
    for p in asked:
        spans = _words(p.text, return_offsets_mapping=True)["offset_mapping"]
        for cls, where in zip(p.classes, p.tokens, strict=True):
            found[p.text[spans[where[0]][0] : spans[where[-1]][1]]] = cls
    assert found == prompt_lookup()
    # A class in two prompts would box the same thing twice.
    homes = [cls for p in asked for cls in set(p.classes)]
    assert len(homes) == len(set(homes))


def test_a_phrase_scores_the_mean_of_its_own_tokens():
    torch = pytest.importorskip("torch")
    from workshop.autolabel import best_phrase

    prompt = build_prompt(_words, {"rock": 7, "garden hose": 3})
    # Tokens: start, rock, full stop, garden, hose, full stop, end.
    probs = torch.tensor([[0.0, 0.1, 0.0, 0.2, 0.8, 0.0, 0.0], [0.0, 0.6, 0.0, 0.1, 0.1, 0.9, 0.0]])

    scores, which = best_phrase(probs.logit(eps=1e-6), prompt)

    assert [prompt.classes[i] for i in which] == [3, 7]
    assert scores.tolist() == pytest.approx([0.5, 0.6], abs=1e-4)


def test_an_object_that_two_prompts_name_gets_the_better_name():
    bin_, trash = (0.6, 14, [100, 100, 200, 300]), (0.4, 24, [101, 100, 200, 299])
    beside, inside = (0.5, 14, [190, 100, 290, 300]), (0.45, 0, [120, 100, 180, 200])

    assert one_per_object([trash, inside, beside, bin_]) == [bin_, beside, inside]


def test_yolo_conversion_clips_to_image():
    cx, cy, w, h = to_yolo([-10, 0, 50, 100], 100, 200)
    assert (cx, cy, w, h) == (0.25, 0.25, 0.5, 0.5)


def _ds(tmp_path, reviewed=True, checks=None):
    """Minimal dataset that passes every gate check except the one under test."""
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for i in range(20):
        (tmp_path / "images" / f"{i}.jpg").write_bytes(b"x")
        (tmp_path / "labels" / f"{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "review.jsonl").write_text(
        "\n".join(
            json.dumps({"image": f"{i}.jpg", "cls": 0, "reviewed": reviewed}) for i in range(20)
        )
    )
    if checks is not None:
        (tmp_path / "spot_checks.jsonl").write_text("\n".join(json.dumps(c) for c in checks))
    return tmp_path


def test_release_blocks_unreviewed_and_missing_spot_checks(tmp_path):
    p = release_check(_ds(tmp_path, reviewed=False))
    assert any("not human-reviewed" in x for x in p) and any("spot checks" in x for x in p)


def test_release_blocks_high_spot_error_rate(tmp_path):
    p = release_check(_ds(tmp_path, checks=[{"image": "0.jpg", "boxes": 10, "errors": 1}]))
    assert p == ["spot-check error rate 10.0% > 2%"]


def test_release_passes_when_reviewed_and_audited(tmp_path):
    assert release_check(_ds(tmp_path, checks=[{"image": "0.jpg", "boxes": 50, "errors": 0}])) == []
