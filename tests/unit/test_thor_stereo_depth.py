"""The Thor's depth chain on a synthetic pair: known disparity in, known metres out.

The rectification, SGBM, ``reprojectImageTo3D`` and the grid are pinned against arithmetic
anyone can check: ``Z = fx * baseline / disparity``. The obstacle geometry is pinned against the
same rotation ``CameraGeometry.project`` uses, so the Thor and the Pi cannot disagree about where
"forward" is.
"""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from tests.unit import _stereo_scene as scene  # noqa: E402
from thor.stereo_sense.config import DepthSettings, Mount, ObstacleSettings  # noqa: E402
from thor.stereo_sense.depth import (  # noqa: E402
    Calibration,
    CalibrationError,
    RectifiedIntrinsics,
    StereoDepth,
    grid_of,
    load_calibration,
    obstacles,
)

FX = FY = 600.0
CX, CY = 320.0, 240.0
BASELINE = 0.06


def _calibration_document(**overrides) -> dict:
    document = {
        "image_size": [640, 480],
        "K_left": [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]],
        "D_left": [0.0, 0.0, 0.0, 0.0, 0.0],
        "K_right": [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]],
        "D_right": [0.0, 0.0, 0.0, 0.0, 0.0],
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "T": [-BASELINE, 0.0, 0.0],
        "baseline_m": BASELINE,
        "rms": 0.3,
    }
    document.update(overrides)
    return document


@pytest.fixture
def calibration(tmp_path) -> Calibration:
    import yaml

    path = tmp_path / "stereo_calibration.yaml"
    path.write_text(yaml.safe_dump(_calibration_document()), encoding="utf-8")
    return load_calibration(path)


def _texture(seed: int = 7) -> np.ndarray:
    """A blurred noise image: enough texture for block matching, no repeated structure."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (480, 640), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(noise, (7, 7), 2), cv2.COLOR_GRAY2BGR)


def _pair(disparity: int) -> tuple[np.ndarray, np.ndarray]:
    """The right eye is the left one shifted left by ``disparity`` px (a fronto-parallel plane)."""
    left = _texture()
    return left, np.roll(left, -disparity, axis=1)


@pytest.mark.parametrize("disparity", [18, 36, 9])
def test_a_known_disparity_gives_the_known_depth(calibration, disparity):
    depth = StereoDepth(calibration, DepthSettings())
    left, right = _pair(disparity)
    frame = depth.compute(left, right)
    expected = FX * BASELINE / disparity
    valid = frame.grid_mm[frame.grid_mm > 0]
    assert valid.size > 100  # most of the frame matched
    assert float(np.median(valid)) / 1000.0 == pytest.approx(expected, rel=0.02)


def test_the_grid_is_the_median_of_a_cell(calibration):
    grid = np.zeros((480, 640), np.uint16)
    valid = np.zeros((480, 640), dtype=bool)
    # One cell (rows 0..19, columns 0..19) with three values: the median is the middle one.
    for row, value in ((0, 1_000), (1, 2_000), (2, 9_000)):
        grid[row, 0] = value
        valid[row, 0] = True
    cells = grid_of(grid, valid, 32, 24)
    assert cells.shape == (24, 32)
    assert cells[0, 0] == 2_000
    assert int(cells.sum()) == 2_000  # every other cell is 0 (no valid depth)


def test_a_grid_that_does_not_divide_the_frame_is_refused():
    with pytest.raises(ValueError):
        grid_of(np.zeros((480, 640), np.uint16), np.zeros((480, 640), dtype=bool), 30, 24)


def test_a_frame_of_the_wrong_size_is_refused(calibration):
    depth = StereoDepth(calibration, DepthSettings())
    with pytest.raises(ValueError):
        depth.compute(np.zeros((240, 320, 3), np.uint8), np.zeros((240, 320, 3), np.uint8))


def test_a_calibration_from_another_frame_size_is_refused(tmp_path):
    import yaml

    path = tmp_path / "cal.yaml"
    path.write_text(yaml.safe_dump(_calibration_document(image_size=[1280, 960])), encoding="utf-8")
    with pytest.raises(CalibrationError, match="1280"):
        load_calibration(path)


def test_a_calibration_without_a_matrix_is_refused(tmp_path):
    import yaml

    document = _calibration_document()
    document.pop("T")
    path = tmp_path / "cal.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(CalibrationError, match="T"):
        load_calibration(path)


def _intrinsics() -> RectifiedIntrinsics:
    return RectifiedIntrinsics(fx=FX, fy=FY, cx=CX, cy=CY)


def _grid_with(rows: dict[int, dict[int, int]]) -> np.ndarray:
    grid = np.zeros((24, 32), np.uint16)
    for row, columns in rows.items():
        for column, millimetres in columns.items():
            grid[row, column] = millimetres
    return grid


def test_a_wall_two_metres_away_is_an_obstacle_at_two_metres():
    # Cells 10..13 (v = 210..280) all at 2 m: a surface in front of the camera.
    grid = _grid_with({row: {column: 2_000 for column in range(14, 18)} for row in (10, 11)})
    found = obstacles(
        grid,
        _intrinsics(),
        Mount(height_m=0.55, pitch_down_deg=12.0),
        ObstacleSettings(min_cells=2),
    )
    assert len(found) == 1
    obstacle = found[0]
    assert obstacle["kind"] == "obstacle" and obstacle["label"] is None
    # Forward distance is 2 m * cos(12 deg) minus the pitch term for the cell's row.
    assert obstacle["distance_m"] == pytest.approx(2.0 * math.cos(math.radians(12)), abs=0.06)
    assert obstacle["height_m"] > 0.10
    assert obstacle["score"] == pytest.approx(1.0)


def test_the_ground_below_the_corridor_is_not_an_obstacle():
    # A far cell low in the frame: at 8 m and 20 deg down it is the ground, not an object.
    grid = _grid_with({23: {column: 6_000 for column in range(14, 18)}})
    found = obstacles(
        grid, _intrinsics(), Mount(height_m=0.55, pitch_down_deg=12.0), ObstacleSettings()
    )
    assert found == []


def test_a_cell_outside_the_corridor_is_ignored():
    # At 2 m the left edge of the frame is 1.03 m to the left: outside the 0.75 m half-width.
    grid = _grid_with({row: {0: 2_000} for row in (10, 11)})
    found = obstacles(
        grid,
        _intrinsics(),
        Mount(height_m=0.55, pitch_down_deg=12.0),
        ObstacleSettings(corridor_half_width_m=0.75),
    )
    assert found == []


def test_a_single_cell_is_not_an_obstacle():
    grid = _grid_with({10: {15: 2_000}})
    found = obstacles(grid, _intrinsics(), Mount(), ObstacleSettings(min_cells=2))
    assert found == []


def test_obstacles_are_sorted_nearest_first():
    grid = _grid_with(
        {
            8: {column: 4_000 for column in range(14, 16)},
            10: {column: 2_000 for column in range(20, 22)},
        }
    )
    found = obstacles(grid, _intrinsics(), Mount(height_m=0.55), ObstacleSettings())
    assert len(found) == 2
    assert found[0]["distance_m"] < found[1]["distance_m"]


def test_a_yawed_camera_moves_the_bearing():
    # A surface left of centre: yawing the camera right swings it further right in the
    # mower's frame (the corridor filter is in that frame, not the camera's).
    grid = _grid_with({row: {column: 2_000 for column in range(14, 16)} for row in (10, 11)})
    straight = obstacles(grid, _intrinsics(), Mount(height_m=0.55), ObstacleSettings())
    turned = obstacles(grid, _intrinsics(), Mount(height_m=0.55, yaw_deg=20.0), ObstacleSettings())
    assert straight and turned
    assert straight[0]["bearing_deg"] < 0.0 < turned[0]["bearing_deg"]


# --- rendered pairs with the mower in the picture (tests/unit/_stereo_scene.py) -------------


def _ahead(
    *,
    front: float | None = scene.FRONT_EDGE_M,
    boxes: tuple = (),
    cylinders: tuple = (),
    height: float = scene.HEIGHT_M,
    pitch: float = scene.PITCH_DOWN_DEG,
) -> list[float]:
    """How far past the mower's front edge each reported obstacle is, through the whole chain."""
    mount = Mount(height_m=height, pitch_down_deg=pitch, front_edge_m=front)
    depth = StereoDepth(scene.CALIBRATION, DepthSettings(), mount)
    pair = scene.render(boxes=boxes, cylinders=cylinders, height_m=height, pitch_down_deg=pitch)
    frame = depth.compute(*pair)
    found = obstacles(frame.grid_mm, depth.intrinsics, mount, ObstacleSettings())
    return [round(obstacle["distance_m"] - scene.FRONT_EDGE_M, 2) for obstacle in found]


def test_without_a_front_edge_the_mowers_own_seat_is_an_obstacle():
    """What the mower reads before the front edge is measured: its own seat back, 0.78 m out."""
    nearest = min(_ahead(front=None)) + scene.FRONT_EDGE_M
    assert nearest == pytest.approx(0.78, abs=0.05)


@pytest.mark.parametrize(("height", "pitch"), [(1.5, 25.0), (1.65, 20.0), (1.4, 30.0)])
def test_the_mower_in_the_picture_is_never_an_obstacle(height, pitch):
    assert _ahead(height=height, pitch=pitch) == []


@pytest.mark.parametrize(
    ("ahead", "tolerance"), [(0.0, 0.1), (0.3, 0.1), (0.7, 0.15), (1.5, 0.2), (3.0, 0.45)]
)
def test_a_person_is_ranged_from_the_front_edge(ahead, tolerance):
    """Stereo range grows coarse with distance: 6 cm between the lenses, 640 px an eye."""
    found = _ahead(cylinders=(scene.person(ahead),))
    assert found, "the person was not seen"
    assert min(found) == pytest.approx(ahead, abs=tolerance)


@pytest.mark.parametrize(
    "subject",
    [
        # A flat face exactly on the front edge, tall enough to stand above what the seat hides.
        {"boxes": (scene.board(0.0, height=1.3),)},
        {"cylinders": (scene.person(0.0, height=1.0, radius=0.13),)},  # a child
    ],
    ids=["board", "child"],
)
def test_what_touches_the_front_edge_is_not_taken_for_the_mower(subject):
    found = _ahead(**subject)
    assert found and min(found) <= 0.1
