"""scripts/stereo_calibrate.py judged by the pair of cameras that comes out: its focal length, its
baseline and the angle between the eyes, from a drawn sweep of the 25 mm board the page asks for."""

from __future__ import annotations

import threading
from collections.abc import Iterable

import numpy as np
import pytest
import requests
import yaml
from drawn_board import Eye, cv2, jpeg, lens

from scripts import stereo_calibrate as tool

F = 400.0  # about 77 degrees across one 640 x 480 eye
D = np.array([0.05, -0.08, 0.0005, -0.0008, 0.0])
LEFT = Eye(lens(F, 1.004 * F, 322.5, 236.5), D, tool.EYE_SIZE)
RIGHT = Eye(lens(1.006 * F, 1.01 * F, 315.5, 243.5), D, tool.EYE_SIZE)
TURN = cv2.Rodrigues(np.radians([0.3, -0.8, 0.4]))[0]  # left eye to right eye
MOVE = np.array([-0.0605, 0.0008, 0.0012])
SQUARE = 0.025


def part(x: float, y: float, z: float, tilt: tuple[float, float, float]) -> bytes:
    """One picture of both eyes, as the relay sends it (quality 45)."""
    turn, middle = cv2.Rodrigues(np.array(tilt))[0], np.array([x, y, z])
    left = LEFT.see_held(turn, middle, SQUARE)
    right = RIGHT.see_held(TURN @ turn, TURN @ middle + MOVE, SQUARE)
    return jpeg(np.hstack([left, right]), 45)


def sweep(count: int, near: float, far: float, tilt: float = 0.5, seed: int = 1) -> list[bytes]:
    rng, parts = np.random.default_rng(seed), []
    for _ in range(count):
        z = rng.uniform(near, far)
        room = np.array([310 / F * z - 0.17, 230 / F * z - 0.12]).clip(0)
        x, y = rng.uniform(-1, 1, 2) * room
        parts.append(part(x, y, z, (*rng.uniform(-tilt, tilt, 2), rng.uniform(-0.1, 0.1))))
    return parts


def empty_eye() -> np.ndarray:
    return np.full((480, 640), 128, np.uint8)


def test_the_default_stream_is_the_relay_on_this_propertys_alta(tmp_path, monkeypatch):
    (tmp_path / "site.env").write_text("ALTA_ADDRESS=10.0.0.63\n")
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(tmp_path / "site.env"))

    args = tool.build_parser().parse_args([])

    assert args.stream_url == "http://10.0.0.63:8090/stereo.mjpeg"


def run(monkeypatch, tmp_path, parts: Iterable[bytes], *words: str) -> tuple[int, dict | None]:
    monkeypatch.setattr(tool, "newest_parts", lambda url, timeout: iter(parts))
    out = tmp_path / "stereo_calibration.yaml"
    code = tool.main(["--out", str(out), *words])
    return code, yaml.safe_load(out.read_text()) if out.exists() else None


def test_the_sweep_the_page_asks_for_gives_the_cameras_back(monkeypatch, tmp_path):
    """Half a metre to 1.3 m: a square is 20 down to 8 pixels wide. The corners were refined in a
    window of 23 pixels, which took in the next corners: focal length 7 to 90 % off, 9 degrees."""
    code, found = run(monkeypatch, tmp_path, sweep(45, 0.5, 1.3))
    assert code == 0
    assert found["K_left"][0][0] == pytest.approx(F, rel=0.015)
    assert found["K_right"][1][1] == pytest.approx(1.01 * F, rel=0.015)
    assert found["baseline_m"] == pytest.approx(0.0605, abs=0.001)
    between = cv2.Rodrigues(np.array(found["R"]) @ TURN.T)[0]
    assert np.degrees(np.linalg.norm(between)) < 0.35


def test_a_board_that_hardly_moves_is_not_fifteen_pairs(monkeypatch, tmp_path, capsys):
    """Three seconds of the stream. It fitted to 0.1 px with the baseline 8 to 19 mm wrong."""
    held = [
        part(-0.05 + 0.006 * i, 0.02, 0.75 + 0.003 * i, (0.1 + 0.01 * i, -0.2, 0.02))
        for i in range(18)
    ]
    code, found = run(monkeypatch, tmp_path, held)
    said = capsys.readouterr()
    assert code == 1 and found is None
    assert "the board is where it already was" in said.out


def test_whoever_holds_the_board_hears_what_counts_and_what_does_not(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tool, "SAY_EVERY_S", 0.0)
    empty = jpeg(np.hstack([empty_eye(), empty_eye()]), 45)
    one = part(0.0, 0.0, 0.7, (0.3, 0.2, 0.0))
    left_only = np.hstack([cv2.imdecode(np.frombuffer(one, np.uint8), 0)[:, :640], empty_eye()])

    run(monkeypatch, tmp_path, [empty, jpeg(left_only, 45), one, one], "--min-pairs", "3")

    assert capsys.readouterr().out.splitlines()[2:6] == [
        "  0/3  left eye: no whole chessboard",
        "  0/3  right eye: no whole chessboard",
        "  1/3 accepted",
        "  1/3  the board is where it already was: move or tilt it",
    ]


def test_ctrl_c_ends_the_sweep_with_what_was_wrong(monkeypatch, tmp_path, capsys):
    def parts():
        yield jpeg(np.hstack([empty_eye(), empty_eye()]), 45)
        raise KeyboardInterrupt

    code, found = run(monkeypatch, tmp_path, parts())

    said = capsys.readouterr()
    assert code == 1 and found is None
    assert "1  left eye: no whole chessboard" in said.out and "Nothing written" in said.err


def test_a_slow_search_gets_the_newest_picture(monkeypatch):
    """Two searches take longer than two pictures are apart: read in order, the pictures would show
    what the hands did long ago."""
    first_taken, all_sent = threading.Event(), threading.Event()

    def stream(url, *, timeout):
        yield b"1"
        first_taken.wait(5)
        yield from (b"2", b"3", b"4")
        all_sent.set()

    monkeypatch.setattr(tool, "iter_parts", stream)
    seen = []
    for picture in tool.newest_parts("", timeout=1):
        seen.append(picture)
        first_taken.set()
        assert all_sent.wait(5)

    assert seen == [b"1", b"4"]


def test_a_stream_that_does_not_come_is_said_plainly(monkeypatch, tmp_path, capsys):
    def nobody(url, *, timeout):
        raise requests.ConnectionError("connection refused")
        yield

    monkeypatch.setattr(tool, "iter_parts", nobody)

    assert tool.main(["--out", str(tmp_path / "out.yaml")]) == 1
    assert "FAILED: the stream does not come: connection refused" in capsys.readouterr().err


def test_boards_that_hardly_tilt_do_not_give_a_focal_length(monkeypatch, tmp_path, capsys):
    code, found = run(monkeypatch, tmp_path, sweep(30, 0.7, 0.9, tilt=0.06), "--max-rms", "10")
    assert code == 1 and found is None
    assert "tilt the board" in capsys.readouterr().err


def corners(count: int, tilt: float, seed: int) -> list[np.ndarray]:
    """What the finder makes of boards shown to the left eye, 0.12 px of noise included."""
    rng, seen = np.random.default_rng(seed), []
    k = lens(F, F, 320.0, 240.0)
    while len(seen) < count:
        turn = np.array([*rng.uniform(-tilt, tilt, 2), rng.uniform(-0.1, 0.1)])
        z = rng.uniform(0.5, 1.3)
        middle = np.array([*rng.uniform(-1, 1, 2) * (320 / F * z, 240 / F * z), z])
        at = middle - cv2.Rodrigues(turn)[0] @ GRID.mean(0)
        dots = cv2.projectPoints(GRID, turn, at.reshape(3, 1), k, D)[0].reshape(-1, 2)
        if (dots > 4).all() and (dots < np.array(tool.EYE_SIZE) - 4).all():
            noisy = dots + rng.normal(0, 0.12, dots.shape)
            seen.append(noisy.astype(np.float32).reshape(-1, 1, 2))
    return seen


GRID = np.zeros((54, 3), np.float32)
GRID[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * SQUARE


@pytest.mark.parametrize("degrees", [0, 1, 2, 3.5])
def test_a_wrong_focal_length_never_counts_as_known(degrees):
    """OpenCV's own error estimate was asked before: of boards held flat it calls a focal length
    exact that is many times too long."""
    for seed in range(6):
        boards = corners(18, np.radians(degrees), seed)
        rms, k, d, *_ = cv2.calibrateCamera([GRID] * 18, boards, tool.EYE_SIZE, None, None)
        spread = tool.focal_spread(boards, GRID, tool.EYE_SIZE, rms, k, d)
        assert spread > tool.FOCAL_SPREAD or k[0, 0] == pytest.approx(F, rel=0.03)


def test_a_well_tilted_sweep_says_how_well_the_focal_length_is_known():
    for seed in range(6):
        boards = corners(30, np.radians(35), seed)
        rms, k, d, *_ = cv2.calibrateCamera([GRID] * 30, boards, tool.EYE_SIZE, None, None)
        spread = tool.focal_spread(boards, GRID, tool.EYE_SIZE, rms, k, d)
        assert spread <= tool.FOCAL_SPREAD
        assert abs(k[0, 0] / F - 1) < 4 * spread
