"""The COCO -> yard map is a labelling decision, so it is pinned here.

Every COCO category kept must *be* the yard thing it is mapped to: a horse is not the `wildlife`
class (deer, rabbit, squirrel, bird, turtle, snake), and a wine glass on a table is not the `glass`
shard a blade must avoid. A wrong mapping here does not fail loudly - it quietly teaches the
detector to stop for a picnic.
"""

from __future__ import annotations

import pytest

from workshop.classes import NAMES
from workshop.coco_to_yard import COCO_TO_YARD, _yolo_box


def test_every_target_is_a_real_yard_class():
    assert set(COCO_TO_YARD.values()) <= set(NAMES)


@pytest.mark.parametrize(
    "category",
    [
        "horse",  # a lawn is not a paddock
        "sheep",
        "cow",
        "bear",  # not in the wildlife prompt list (deer, rabbit, squirrel, bird, turtle, snake)
        "wine glass",  # tableware, not a shard on the grass
        "vase",  # indoor decor, not a garden ornament
        "bottle",  # overwhelmingly kitchen/table scenes
        "car",  # never a yard obstacle we want the mower to stop for
    ],
)
def test_semantic_traps_are_dropped(category: str):
    assert category not in COCO_TO_YARD


def test_the_kept_categories_are_the_ones_a_mower_meets():
    assert COCO_TO_YARD["deer"] == "wildlife"
    assert COCO_TO_YARD["bird"] == "wildlife"
    assert COCO_TO_YARD["cat"] == "pet" and COCO_TO_YARD["dog"] == "pet"
    assert COCO_TO_YARD["potted plant"] == "planter"
    assert COCO_TO_YARD["bicycle"] == "bicycle"


def test_boxes_become_fractions_and_are_clamped():
    cx, cy, w, h = _yolo_box([100.0, 50.0, 200.0, 100.0], 400.0, 200.0)
    assert (round(cx, 4), round(cy, 4), round(w, 4), round(h, 4)) == (0.5, 0.5, 0.5, 0.5)

    # a box that runs off the frame is clamped, never negative or above one
    cx, cy, w, h = _yolo_box([-50.0, -20.0, 200.0, 100.0], 100.0, 100.0)
    assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
    assert 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0


def test_a_val_conversion_is_written_as_an_explicit_val_split(tmp_path):
    """COCO val2017 must land in images/val: a flat dir is md5-split 90/10 into training."""
    import json

    from PIL import Image

    from workshop.coco_to_yard import convert

    (tmp_path / "src").mkdir()
    Image.new("RGB", (64, 48)).save(tmp_path / "src" / "a.jpg")
    ann = {
        "categories": [{"id": 1, "name": "person"}],
        "images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 48}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [8, 8, 16, 16], "iscrowd": 0}],
    }
    ann_path = tmp_path / "instances.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    out = tmp_path / "yard"
    manifest = convert(tmp_path / "src", ann_path, out, split="val", link=False)

    assert manifest["split"] == "val"
    assert (out / "images" / "val" / "a.jpg").is_file()
    assert (out / "labels" / "val" / "a.txt").is_file()
    assert not (out / "images" / "a.jpg").exists()
    assert "val: images/val" in (out / "data.yaml").read_text(encoding="utf-8")
