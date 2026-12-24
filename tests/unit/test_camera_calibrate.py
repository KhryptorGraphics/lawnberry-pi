"""scripts/camera_calibrate.py on boards drawn through a known lens from a known place
(``drawn_board.py``, which shares no maths with the tool or with the ground geometry)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from drawn_board import Eye, cv2, jpeg, lens

from backend.src.nav.camera_ground import CameraConfig, Mount, ground_points
from scripts import camera_calibrate as tool

FRAME = (960, 540)
D = np.array([0.12, -0.21, 0.001, -0.002, 0.04])
CAMERA = Eye(lens(800.0, 805.0, 493.0, 262.0), D, FRAME)
SQUARE = 0.05
SHIPPED = tool.REPO / "config" / "cutline.yaml"


def in_hand(x: float, y: float, z: float, tilt: tuple[float, float, float]) -> np.ndarray:
    """A board held in front of the camera, its middle at (x, y, z) in camera axes."""
    return CAMERA.see_held(cv2.Rodrigues(np.array(tilt))[0], np.array([x, y, z]), SQUARE)


def on_ground(mount: Mount, ahead: float, left: float) -> np.ndarray:
    """A board on the ground, seen from the mower: ground axes are ahead, left, up."""
    pitch, yaw, roll = np.radians([mount.pitch_down_deg, mount.yaw_deg, mount.roll_deg])
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    level = np.array([np.sin(yaw), -np.cos(yaw), 0.0])  # to the right, before the roll
    under = np.cross(forward, level)
    right = np.cos(roll) * level + np.sin(roll) * under
    axes = np.column_stack([right, np.cross(forward, right), forward])
    at = np.array([mount.forward_m, mount.left_m, mount.height_m])
    return CAMERA.see(axes, at, SQUARE, (ahead, left))


def poses(count: int, seed: int = 3) -> list[tuple]:
    """Boards over the whole picture, near and far, tilted every way."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        z = rng.uniform(1.0, 1.7)
        room = np.array([0.56 * z - 0.34, 0.31 * z - 0.26]).clip(0.0)
        side = np.array([i % 3 - 1, i // 3 % 3 - 1]) * room
        out.append((*side, z, tuple(rng.uniform(-0.5, 0.5, 2)) + (rng.uniform(-0.1, 0.1),)))
    return out


def save(path, grey, stretch=None) -> str:
    path.write_bytes(jpeg(grey, 85, stretch))
    return str(path)


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "cutline.yaml"
    path.write_text(SHIPPED.read_text().replace("[1920, 1080]", str(list(FRAME))))
    return path


def camera_of(config) -> CameraConfig:
    return CameraConfig(**yaml.safe_load(config.read_text())["camera"])


def measure(config, folder, *more) -> int:
    return tool.main(["lens", str(folder), "--config", str(config), "--square-mm", "50", *more])


@pytest.mark.parametrize("stretch", [None, 640])
def test_the_lens_comes_out_of_the_frame_and_of_the_altas_stretch_alike(config, tmp_path, stretch):
    boards = tmp_path / "boards"
    boards.mkdir()
    for i, pose in enumerate(poses(18)):
        save(boards / f"{i:03}.jpg", in_hand(*pose), stretch)
    before = config.read_text()
    assert measure(config, boards) == 0
    found = camera_of(config).intrinsics
    assert (found.fx, found.fy) == (pytest.approx(800, rel=0.01), pytest.approx(805, rel=0.01))
    assert (found.cx, found.cy) == (pytest.approx(493, abs=4), pytest.approx(262, abs=4))
    # What counts is where a picture point looks, in the whole picture.
    down = Mount(height_m=1.0, pitch_down_deg=45.0)
    camera = camera_of(config).model_copy(update={"mount": down})
    pick = np.random.default_rng(0).choice(len(CAMERA.rays), 500)  # four rays a pixel
    row, column = np.divmod(pick, 2 * FRAME[0])
    uv = (np.stack([column, row], axis=-1) / 2 + 0.25) / FRAME
    x, y = ground_points(uv, camera).T
    s = np.sqrt(0.5)  # back from the ground to the camera's own axes
    seen = np.column_stack([-y, s - s * x, s + s * x])
    true = CAMERA.rays[pick]
    cosine = (seen * true).sum(1) / np.linalg.norm(seen, axis=1) / np.linalg.norm(true, axis=1)
    off = np.degrees(np.arccos(np.nanmin(cosine.clip(-1, 1))))
    assert off < (0.5 if stretch else 0.15)  # degrees; the stretch has two thirds of the width
    # Every other line of the file is as it was.
    changed = [
        a
        for a, b in zip(before.splitlines(), config.read_text().splitlines(), strict=True)
        if a != b
    ]
    assert len(changed) == 1 and changed[0].startswith("  intrinsics: null")


@pytest.mark.parametrize(
    ("count", "same", "reason"),
    [
        (6, False, "6 usable boards, 15 needed"),
        (20, True, "usable boards, 15 needed"),  # one place, again and again
    ],
)
def test_too_few_different_boards_are_refused(config, tmp_path, capsys, count, same, reason):
    boards = tmp_path / "boards"
    boards.mkdir()
    for i, pose in enumerate(poses(count)):
        save(boards / f"{i:03}.jpg", in_hand(*(poses(1)[0] if same else pose)))
    before = config.read_text()
    assert measure(config, boards) == 1
    assert reason in capsys.readouterr().err and config.read_text() == before


def test_boards_that_leave_part_of_the_picture_out_or_never_tilt_are_refused(
    config, tmp_path, capsys
):
    boards = tmp_path / "boards"
    boards.mkdir()
    for i in range(16):
        x, y = (i % 4) * 0.12, (i // 4) * 0.12 - 0.18
        save(boards / f"{i:03}.jpg", in_hand(x, y, 1.6, (0.0, 0.0, 0.0)))
    assert measure(config, boards, "--min-boards", "10") == 1
    said = capsys.readouterr().err
    assert "no board reached the upper left" in said and "tilt the board" in said
    assert camera_of(config).intrinsics is None


def test_pictures_of_another_size_are_another_lens(config, tmp_path, capsys):
    boards = tmp_path / "boards"
    boards.mkdir()
    save(boards / "0.jpg", in_hand(0, 0, 0.9, (0.1, 0.1, 0.0))[:, 60:900])
    assert measure(config, boards) == 1
    assert "840 x 540" in capsys.readouterr().err


TRUE = Mount(
    height_m=1.18, pitch_down_deg=31.0, yaw_deg=-3.0, roll_deg=1.5, forward_m=0.35, left_m=0.06
)


def known_lens(config) -> None:
    numbers = {"fx": 800.0, "fy": 805.0, "cx": 493.0, "cy": 262.0, "distortion": D.tolist()}
    tool.write_camera(config, "intrinsics", numbers)


def mount(config, *boards) -> int:
    words = [str(w) for board in boards for w in ("--board", *board)]
    return tool.main(["mount", *words, "--config", str(config), "--square-mm", "50"])


def test_the_mount_comes_out_of_two_boards_on_the_ground(config, tmp_path):
    known_lens(config)
    one = save(tmp_path / "a.jpg", on_ground(TRUE, 2.0, 0.0))
    two = save(tmp_path / "b.jpg", on_ground(TRUE, 2.6, 0.4), 960)  # the stretch does as well
    assert mount(config, (one, 2.0, 0.0), (two, 2.6, 0.4)) == 0
    found = camera_of(config).mount
    for name in Mount.model_fields:
        close = 0.15 if name.endswith("_deg") else 0.01
        assert getattr(found, name) == pytest.approx(getattr(TRUE, name), abs=close), name


def test_a_mount_that_cannot_be_trusted_is_refused(config, tmp_path, capsys):
    one = save(tmp_path / "a.jpg", on_ground(TRUE, 2.0, 0.0))
    two = save(tmp_path / "b.jpg", on_ground(TRUE, 2.6, 0.4))
    assert mount(config, (one, 2.0, 0.0), (two, 2.6, 0.4)) == 1
    assert "the lens comes first" in capsys.readouterr().err
    known_lens(config)
    assert mount(config, (one, 2.0, 0.0)) == 1
    assert "two boards" in capsys.readouterr().err
    assert mount(config, (one, 2.0, 0.0), (two, 2.75, 0.4)) == 1  # a tape read wrongly
    assert "disagree: forward_m by 0.15" in capsys.readouterr().err
    across = on_ground(TRUE.model_copy(update={"yaw_deg": 87.0}), 0.4, 1.7)
    three = save(tmp_path / "c.jpg", across)
    assert mount(config, (three, 0.4, 1.7), (one, 2.0, 0.0)) == 1
    assert "lies across" in capsys.readouterr().err
    assert camera_of(config).mount is None
