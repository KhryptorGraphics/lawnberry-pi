"""The Pi and the Thor map a raw pixel into the rectified picture the grid describes alike."""

from __future__ import annotations

import pytest
import yaml

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from backend.src.services.thor_stereo_service import _Rectification  # noqa: E402
from thor.stereo_sense.config import DepthSettings  # noqa: E402
from thor.stereo_sense.depth import StereoDepth, load_calibration  # noqa: E402

POINTS = [(0.05, 0.1), (0.5, 0.5), (0.9, 0.85), (0.2, 0.95), (0.97, 0.03)]


@pytest.fixture
def calibration(tmp_path):
    """A lens with distortion and a right camera turned a little, so rectification moves."""
    k = [[320.0, 0.0, 318.0], [0.0, 322.0, 243.0], [0.0, 0.0, 1.0]]
    turn, _ = cv2.Rodrigues(np.array([0.01, -0.03, 0.02]))
    document = {
        "image_size": [640, 480],
        "K_left": k,
        "D_left": [-0.12, 0.05, 0.001, -0.001, 0.0],
        "K_right": k,
        "D_right": [-0.1, 0.04, 0.0, 0.001, 0.0],
        "R": turn.tolist(),
        "T": [-0.06, 0.002, 0.003],
    }
    path = tmp_path / "stereo_calibration.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_the_thor_maps_a_raw_point_where_the_pi_does(calibration):
    thor = StereoDepth(load_calibration(calibration), DepthSettings())
    pi = _Rectification.read(calibration.read_bytes())

    for x, y in POINTS:
        u, v, *_ = pi.locate(x * 640, y * 480)
        assert thor.to_rectified(x, y) == pytest.approx((u / 640, v / 480))


def test_the_mapping_undoes_the_rectification_remap(calibration):
    loaded = load_calibration(calibration)
    thor = StereoDepth(loaded, DepthSettings())
    pi = _Rectification.read(calibration.read_bytes())
    # Where each rectified pixel is read from in the raw picture.
    raw_x, raw_y = cv2.initUndistortRectifyMap(
        loaded.k_left, loaded.d_left, pi.r1, pi.p1, (640, 480), cv2.CV_32FC1
    )

    moved = 0.0
    for u, v in [(100, 100), (320, 240), (540, 400), (50, 430), (600, 40)]:
        x, y = float(raw_x[v, u]) / 640, float(raw_y[v, u]) / 480
        back = thor.to_rectified(x, y)
        assert back == pytest.approx((u / 640, v / 480), abs=0.5 / 640)
        moved = max(moved, abs(back[0] - x) * 640)
    assert moved > 5  # the mapping matters for this lens
