"""scripts/stereo_calibrate.py judged by the pair of cameras that comes out: its focal length, its
baseline and the angle between the eyes, from a drawn sweep of the 25 mm board the page asks for."""

from __future__ import annotations

import numpy as np
import pytest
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


def run(monkeypatch, tmp_path, parts: list[bytes], *words: str) -> tuple[int, dict | None]:
    monkeypatch.setattr(tool, "iter_parts", lambda url, timeout: iter(parts))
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


def test_boards_that_hardly_tilt_do_not_give_a_focal_length(monkeypatch, tmp_path, capsys):
    code, found = run(monkeypatch, tmp_path, sweep(30, 0.7, 0.9, tilt=0.06), "--max-rms", "10")
    assert code == 1 and found is None
    assert "tilt the board" in capsys.readouterr().err
