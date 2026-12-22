"""The stereo depth view: a left/right pair with a known horizontal shift comes back as that
disparity, painted red for near and blue for far, black where the eyes did not agree.

The colour scale and the settings need nothing but numpy; the matching itself needs OpenCV (the
Pi has it from apt, CI's ``uv sync`` does not), so those tests skip where it is absent.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from backend.src.services import stereo_depth
from backend.src.services.stereo_depth import (
    DEFAULT_SETTINGS,
    DepthSettings,
    DepthUnavailable,
    StereoDepth,
    colorize_disparity,
    depth_legend,
)

H, W = 240, 320  # at or under the matcher's working width, so disparities are not rescaled


def _texture(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Random 3x3-pixel patches: texture a block matcher can lock onto, without per-pixel noise."""
    cells = rng.integers(0, 256, (rows // 3 + 1, cols // 3 + 1), dtype=np.uint8)
    return np.repeat(np.repeat(cells, 3, axis=0), 3, axis=1)[:rows, :cols]


def _pair(ground: int, box: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """A pair of BGR eyes: textured ground ``ground`` px further left in the right eye, and a box
    (rows 70..170, columns 110..230 of the left eye) ``box`` px further left: nearer."""
    rng = np.random.default_rng(seed)
    base = _texture(rng, H, W)
    patch = _texture(rng, 100, 120)
    left = base.copy()
    right = np.roll(base, -ground, axis=1)  # right(x - d) = left(x)
    left[70:170, 110:230] = patch
    right[70:170, 110 - box : 230 - box] = patch
    return (np.dstack([left] * 3), np.dstack([right] * 3))


GROUND = (slice(185, 230), slice(60, 105))  # rows, columns: bare ground in the left eye
# (the first 48 columns of the left eye are out of the matcher's reach: nothing to the left)
BOX = (slice(90, 150), slice(140, 200))  # inside the box in the left eye


def _region(disparity16: np.ndarray, where: tuple[slice, slice]) -> np.ndarray:
    """The matched disparities (pixels) in ``where``."""
    values = disparity16[where] / 16.0
    return values[disparity16[where] >= 0]


# --- the colour scale (numpy only) ----------------------------------------------------------


def test_painting_a_disparity_map_gives_a_bgr_picture_of_the_same_size():
    disparity16 = np.full((6, 9), 8 * 16, np.int16)
    painted = colorize_disparity(disparity16, 48)
    assert painted.shape == (6, 9, 3) and painted.dtype == np.uint8


def test_unmatched_pixels_are_black_and_matched_ones_never_are():
    disparity16 = np.array([[-16, 0, 16, 47 * 16, 400 * 16]], np.int16)
    painted = colorize_disparity(disparity16, 48)
    assert painted[0, 0].tolist() == [0, 0, 0]
    # a matched pixel is a colour, even at zero disparity (far): never confused with "no match"
    assert all(painted[0, i].any() for i in range(1, 5))


def test_near_is_warm_far_is_cool():
    disparity16 = np.array([[0, 47 * 16]], np.int16)
    far, near = colorize_disparity(disparity16, 48)[0]
    assert far[0] > far[2]  # BGR: blue beats red
    assert near[2] > near[0]  # red beats blue


def test_the_scale_is_fixed_not_stretched_to_each_frame():
    """A disparity keeps its colour whatever else is in the picture (no flicker, honest key)."""
    alone = colorize_disparity(np.array([[10 * 16, 10 * 16]], np.int16), 48)
    crowded = colorize_disparity(np.array([[10 * 16, 47 * 16]], np.int16), 48)
    assert alone[0, 0].tolist() == crowded[0, 0].tolist()


def test_a_disparity_beyond_the_scale_is_clipped_not_wrapped():
    beyond = colorize_disparity(np.array([[300 * 16]], np.int16), 48)
    top = colorize_disparity(np.array([[48 * 16]], np.int16), 48)
    assert beyond[0, 0].tolist() == top[0, 0].tolist()


def test_the_painter_wants_a_two_dimensional_map():
    with pytest.raises(ValueError, match="two-dimensional"):
        colorize_disparity(np.zeros((2, 2, 3), np.int16), 48)


def test_the_legend_names_the_ramp_and_its_scale():
    legend = depth_legend(48)
    assert legend["scale_px"] == 48 and legend["unmatched"] == [0, 0, 0]
    assert legend["near"][0] > legend["near"][2]  # RGB: near is red
    assert legend["far"][2] > legend["far"][0]  # far is blue


@pytest.mark.parametrize(
    "bad",
    [
        {"work_width": 32},
        {"num_disparities": 40},
        {"num_disparities": 0},
        {"block_size": 4},
        {"block_size": 1},
    ],
)
def test_settings_that_cannot_match_are_refused(bad):
    with pytest.raises(ValueError):
        DepthSettings(**bad)


def test_the_default_budget_is_a_quarter_resolution_match():
    # 480 px wide eyes (a 1280 px eye is 0.375x), a 48 px search: the Pi 5's CPU budget
    assert (DEFAULT_SETTINGS.work_width, DEFAULT_SETTINGS.num_disparities) == (480, 48)


# --- matching (needs OpenCV) ----------------------------------------------------------------


def test_a_pair_that_is_not_one_pair_is_refused_before_anything_is_computed():
    eye = np.zeros((H, W, 3), np.uint8)
    with pytest.raises(ValueError):
        StereoDepth().compute(eye, eye[:, :-1])
    with pytest.raises(ValueError):
        StereoDepth().compute(eye.astype(np.float32), eye.astype(np.float32))


def test_without_opencv_depth_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)  # `import cv2` raises ImportError
    eye = np.zeros((H, W, 3), np.uint8)
    with pytest.raises(DepthUnavailable, match="OpenCV"):
        StereoDepth().compute(eye, eye)


def test_a_known_shift_comes_back_as_that_disparity_and_nearer_is_larger():
    pytest.importorskip("cv2")
    result = StereoDepth().compute(*_pair(ground=4, box=36))
    ground = _region(result.disparity16, GROUND)
    box = _region(result.disparity16, BOX)
    assert ground.size > 0.8 * 45 * 45 and box.size > 0.8 * 60 * 60  # most of both matched
    assert np.median(ground) == pytest.approx(4, abs=1.0)
    assert np.median(box) == pytest.approx(36, abs=1.0)
    assert np.median(box) > np.median(ground)  # the sign: nearer is a larger disparity


def test_the_picture_is_the_map_painted_and_unmatched_is_black():
    pytest.importorskip("cv2")
    result = StereoDepth().compute(*_pair(ground=4, box=36))
    assert result.image.shape == (H, W, 3) and result.image.dtype == np.uint8
    assert (result.width, result.height) == (W, H)
    matched = result.disparity16 >= 0
    assert not result.image[~matched].any()  # black where the eyes did not agree ...
    assert result.image[matched].any(axis=-1).all()  # ... and nowhere else
    box, ground = result.image[BOX].reshape(-1, 3), result.image[GROUND].reshape(-1, 3)
    assert box[:, 2].mean() > box[:, 0].mean()  # the near box is warm
    assert ground[:, 0].mean() > ground[:, 2].mean()  # the far ground is cool
    assert result.valid_fraction == pytest.approx(matched.mean())
    assert 0.5 < result.valid_fraction <= 1.0
    assert result.compute_ms > 0


def test_eyes_swapped_leave_no_positive_disparity_where_the_scene_was():
    """The sign convention: the right eye sees things further left. Hand the matcher the eyes
    the wrong way round and the ground is not found at its shift any more."""
    pytest.importorskip("cv2")
    left, right = _pair(ground=4, box=36)
    right_way = StereoDepth().compute(left, right)
    wrong_way = StereoDepth().compute(right, left)
    found = np.abs(_region(wrong_way.disparity16, GROUND) - 4) < 1.0
    assert found.mean() < 0.2 if found.size else True
    assert right_way.valid_fraction > wrong_way.valid_fraction


def test_a_flat_picture_has_nothing_to_match_and_is_black_not_far():
    """A dark, clipped or blank frame cannot be matched. The matcher alone would call it all
    "zero disparity" (far); the picture is black and valid_fraction is 0 instead."""
    pytest.importorskip("cv2")
    for level in (0, 12, 255):
        flat = np.full((H, W, 3), level, np.uint8)
        result = StereoDepth().compute(flat, flat)
        assert result.valid_fraction == 0.0
        assert not result.image.any()


def test_flat_patches_inside_a_textured_scene_are_black_too():
    pytest.importorskip("cv2")
    left, right = _pair(ground=4, box=36)
    left[:, 250:], right[:, 250:] = 255, 255  # a clipped-white band on the right
    result = StereoDepth().compute(left, right)
    assert not result.image[:, 262:].any()  # black (the window around the edge may reach in)
    assert result.valid_fraction > 0.4  # and the rest still matched


def test_eyes_larger_than_the_working_width_are_shrunk_first():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(5)
    base = _texture(rng, 480, 640)
    left = np.dstack([base] * 3)
    right = np.dstack([np.roll(base, -16, axis=1)] * 3)  # 16 px at 640 wide ...
    settings = DepthSettings(work_width=320, num_disparities=32)
    result = StereoDepth(settings).compute(left, right)
    assert (result.width, result.height) == (320, 240)  # ... is 8 px at 320 wide
    middle = _region(result.disparity16, (slice(60, 180), slice(60, 260)))
    assert np.median(middle) == pytest.approx(8, abs=1.0)


def test_the_module_imports_without_opencv_or_the_camera():
    assert stereo_depth.DEFAULT_SETTINGS is DEFAULT_SETTINGS
