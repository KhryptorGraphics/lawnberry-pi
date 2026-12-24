"""The ground-type model's decoder (``yard_perception.ground``) and scores (``ground_score``).

The decoder reads the model's cell scores straight at the raw picture's pixels, so a boundary must
land where it is in the raw picture and the letterbox padding must never reach an edge. The scores
must never turn "cannot be measured" into "safe": a source whose masks mark only lawn has no safety
share, not a share of zero.
"""

from __future__ import annotations

import numpy as np
import pytest

from workshop.ground_score import MIN_PICTURES, Tally, summarise
from yard_perception.ground import (
    CLASSES,
    DRIVABLE,
    INPUT_SIZE,
    ModelError,
    decode,
    letterbox,
    letterbox_geometry,
)

CELLS = INPUT_SIZE // 8
LAWN, PATH, WATER, ROCK, SKY = (
    CLASSES.index(name) for name in ("lawn", "path", "water", "hard_obstacle", "sky_or_far")
)
#: Raw pictures (height, width): the Pi camera's 16:9, a 4:3 one that needs no resize, an upright
#: one, a scale that leaves half pixels of padding, and one that is scaled up.
SIZES = [(1080, 1920), (480, 640), (640, 480), (427, 640), (375, 500), (700, 1000), (97, 301)]


def cell_centres() -> np.ndarray:
    return np.arange(CELLS) * 8 + 4


def scores_of(class_map: np.ndarray) -> np.ndarray:
    """Model output whose best class in each cell is the one in ``class_map``."""
    return (np.arange(len(CLASSES))[:, None, None] == class_map).astype(np.float32) * 4.0


@pytest.mark.parametrize(
    "size,geometry",
    [
        ((1080, 1920), (360, 640, 140, 0)),
        ((480, 640), (480, 640, 80, 0)),
        ((640, 480), (640, 480, 0, 80)),
        ((427, 640), (427, 640, 106, 0)),  # 106.5 pixels of padding on either side
        ((3000, 4000), (480, 640, 80, 0)),
        ((375, 500), (480, 640, 80, 0)),  # scaled up
    ],
)
def test_letterbox_geometry(size, geometry):
    assert letterbox_geometry(*size) == geometry


def test_the_input_is_the_one_ultralytics_makes():
    """Same pixels as the training library's own predictor (workshop env only)."""
    augment = pytest.importorskip("ultralytics.data.augment")
    rng = np.random.default_rng(1)
    for height, width in SIZES:
        frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        theirs = augment.LetterBox((INPUT_SIZE, INPUT_SIZE), auto=False)(image=frame)
        theirs = theirs[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        np.testing.assert_array_equal(letterbox(frame), theirs)


def test_the_input_is_rgb_in_0_to_1_with_grey_padding():
    pytest.importorskip("cv2")  # CI installs no OpenCV
    blue = np.zeros((100, 200, 3), dtype=np.uint8)
    blue[..., 0] = 255  # OpenCV order is BGR
    given = letterbox(blue)
    assert given.shape == (1, 3, INPUT_SIZE, INPUT_SIZE) and given.dtype == np.float32
    assert given[0, :, 320, 320].tolist() == [0.0, 0.0, 1.0]
    assert given[0, :, 5, 320].tolist() == pytest.approx([114 / 255] * 3)


@pytest.mark.parametrize("size", SIZES)
def test_the_padding_never_reaches_the_picture(size):
    """Cells outside the picture say water; no pixel of the picture may."""
    new_height, new_width, top, left = letterbox_geometry(*size)
    centres = cell_centres()
    inside = ((centres >= top) & (centres <= top + new_height))[:, None] & (
        (centres >= left) & (centres <= left + new_width)
    )[None, :]
    classes = decode(scores_of(np.where(inside, LAWN, WATER)), size)
    assert classes.shape == size and classes.dtype == np.uint8
    assert np.unique(classes).tolist() == [LAWN]


@pytest.mark.parametrize("size", SIZES)
def test_a_boundary_lands_where_it_is_in_the_raw_picture(size):
    """Left of an input column: path. Right of it: lawn. The same up and down."""
    height, width = size
    new_height, new_width, top, left = letterbox_geometry(height, width)
    centres = cell_centres()
    # the middle of the picture, on the edge between two cells
    edge_x, edge_y = 8 * round((left + new_width / 2) / 8), 8 * round((top + new_height / 2) / 8)

    across = decode(scores_of(np.broadcast_to(centres < edge_x, (CELLS, CELLS)) * PATH), size)
    raw_x = (edge_x - left) * width / new_width  # pixel coordinate of that edge in the raw picture
    for row in (0, height // 2, height - 1):
        path = np.flatnonzero(across[row] == PATH)
        assert path.tolist() == list(range(path.size))  # one run from the left edge
        assert abs(path.size - raw_x) <= 1

    down = decode(
        scores_of(np.broadcast_to((centres < edge_y)[:, None], (CELLS, CELLS)) * PATH), size
    )
    raw_y = (edge_y - top) * height / new_height
    for column in (0, width // 2, width - 1):
        path = np.flatnonzero(down[:, column] == PATH)
        assert path.tolist() == list(range(path.size))
        assert abs(path.size - raw_y) <= 1


def test_with_nothing_to_pad_or_resize_it_reads_what_the_library_reads():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    scores = rng.standard_normal((len(CLASSES), CELLS, CELLS)).astype(np.float32)
    theirs = torch.nn.functional.interpolate(
        torch.from_numpy(scores)[None],
        (INPUT_SIZE, INPUT_SIZE),
        mode="bilinear",
        align_corners=False,
    )[0].argmax(0)
    assert (decode(scores[None], (INPUT_SIZE, INPUT_SIZE)) != theirs.numpy()).mean() < 1e-5


def test_decode_does_not_depend_on_the_size_of_its_bands():
    rng = np.random.default_rng(3)
    scores = rng.standard_normal((len(CLASSES), CELLS, CELLS)).astype(np.float32)
    np.testing.assert_array_equal(
        decode(scores, (301, 517), band=7), decode(scores, (301, 517), band=10_000)
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_scores_that_are_not_numbers_are_refused_not_read_as_lawn(bad):
    scores = scores_of(np.full((CELLS, CELLS), WATER))
    scores[:, 3, 3] = bad
    with pytest.raises(ModelError):
        decode(scores, (480, 640))


@pytest.mark.parametrize("shape", [(150, CELLS, CELLS), (len(CLASSES), CELLS, CELLS // 2)])
def test_another_models_output_is_refused(shape):
    with pytest.raises(ModelError):
        decode(np.zeros(shape, dtype=np.float32), (480, 640))


def picture(*parts: tuple[int, int]) -> np.ndarray:
    """A 1-row mask made of ``(class, pixels)`` runs."""
    return np.concatenate([np.full(n, c, dtype=np.uint8) for c, n in parts])[None]


def test_the_share_of_not_drivable_ground_called_drivable():
    tally = Tally()
    truth = picture((WATER, 100), (ROCK, 100), (SKY, 100), (LAWN, 100), (255, 100))
    said = picture(
        (LAWN, 30), (WATER, 70), (ROCK, 100), (LAWN, 100), (WATER, 10), (LAWN, 90), (LAWN, 100)
    )
    tally.add(truth, said)
    block = summarise({"garden": tally})["sources"]["garden"]
    assert block["called_drivable"] == pytest.approx(
        30 / 200
    )  # sky is not ground; 255 is not scored
    assert block["called_drivable_by_class"][WATER] == pytest.approx(0.3)
    assert block["called_drivable_by_class"][ROCK] == 0.0
    assert block["called_drivable_by_class"][SKY] == 1.0
    assert block["drivable_called_not"] == pytest.approx(0.1)
    assert block["iou"][WATER] == pytest.approx(70 / (100 + 10))
    assert block["iou"][PATH] is None  # none in the pictures
    assert "lawn" in DRIVABLE and "water" not in DRIVABLE


def test_masks_that_mark_only_lawn_cannot_answer_the_safety_question():
    tally = Tally()
    for _ in range(MIN_PICTURES):
        tally.add(picture((LAWN, 50), (255, 50)), picture((LAWN, 100)))
    block = summarise({"lawn_only": tally})["sources"]["lawn_only"]
    assert block["called_drivable"] is None
    assert block["pictures_with_not_drivable"] == 0


def test_a_source_with_too_few_pictures_is_not_judged():
    few, many = Tally(), Tally()
    for _ in range(3):
        few.add(picture((WATER, 50), (LAWN, 50)), picture((WATER, 100)), recording="pond")
    for _ in range(MIN_PICTURES):
        many.add(picture((LAWN, 100)), picture((LAWN, 100)))
    summary = summarise({"few": few, "many": many})
    assert summary["sources"]["few"]["judged_classes"] == []
    assert summary["sources"]["few"]["miou"] is None
    assert summary["sources"]["few"]["recordings"] == 1
    assert summary["sources"]["many"]["judged_classes"] == ["lawn"]
    assert summary["sources"]["many"]["miou"] == 1.0
    # pooled over both, lawn and water are judged by all their pictures
    assert summary["all"]["judged_classes"] == ["lawn"]
    assert summary["all"]["with_class"][WATER] == 3


def test_a_stopped_scoring_run_continues_with_the_same_numbers():
    rng = np.random.default_rng(4)
    pairs = [
        (
            rng.integers(0, len(CLASSES), (20, 30), np.uint8),
            rng.integers(0, len(CLASSES), (20, 30), np.uint8),
        )
        for _ in range(6)
    ]
    whole, first = Tally(), Tally()
    for index, (truth, said) in enumerate(pairs):
        whole.add(truth, said, recording=f"r{index % 2}")
    for index, (truth, said) in enumerate(pairs[:3]):
        first.add(truth, said, recording=f"r{index % 2}")
    second = Tally.from_dict(first.to_dict())
    for index, (truth, said) in enumerate(pairs[3:], start=3):
        second.add(truth, said, recording=f"r{index % 2}")
    assert second.to_dict() == whole.to_dict()


@pytest.mark.parametrize("unknown", [len(CLASSES), 200])
def test_a_mask_with_an_unknown_class_is_refused(unknown):
    with pytest.raises(ValueError):
        Tally().add(picture((unknown, 4)), picture((LAWN, 4)))


def test_a_mask_of_another_size_is_refused():
    with pytest.raises(ValueError):
        Tally().add(np.zeros((4, 5), np.uint8), np.zeros((5, 4), np.uint8))
