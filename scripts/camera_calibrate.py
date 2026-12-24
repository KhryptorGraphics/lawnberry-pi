#!/usr/bin/env python3
"""Measure the Pi Camera with a chessboard: its lens, then where it sits on the mower.

The cut line is placed on the ground, and this mower's own pictures are labelled, with these numbers
(``camera`` in ``config/cutline.yaml``; the geometry is ``backend/src/nav/camera_ground.py``). Steps
for the owner: docs/runbooks/cutline-data.md. Run on the Pi or the Thor (OpenCV, Pillow, PyYAML):

    camera_calibrate.py lens data/captures/lens-1.rejected/frames      # a recording of the board
    camera_calibrate.py lens http://127.0.0.1:8081/api/v2/camera/stream.mjpeg
    camera_calibrate.py mount --board a.jpg 2.50 0.00 --board b.jpg 3.50 0.60

``lens``: move a 9 x 6 inner-corner board through the whole picture, near and far, tilted about 30
degrees both ways.
Pictures are the camera's own (``frame`` in the configuration) or the square stretch of them that
the Alta gets (``/api/v2/camera/npu-frame?size=1280``); the numbers are those of ``frame`` either
way. Another size is another crop of the sensor, so another lens: it is refused.

``mount``: the board lies flat on the ground ahead of the mower, its long side pointing straight
ahead. For each picture give the middle of the board, in metres ahead of and to the left of the
turning point (the middle between the drive wheels). Two places at least: they must agree.

Exit status: 0 and the configuration is written, 1 and nothing is written, with every reason.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from backend.src.nav.camera_ground import (  # noqa: E402
    CameraConfig,
    Intrinsics,
    Mount,
    ground_points,
)
from scripts.stereo_calibrate import (  # noqa: E402
    FOCAL_SPREAD,
    Rejections,
    find_board,
    focal_spread,
    has_moved,
    iter_parts,
)

MAX_PICTURES = 400  # of a recording, evenly spread; the search takes a second a picture on the Pi
NINTHS = ("upper left", "upper middle", "upper right", "left", "middle", "right")
NINTHS += ("lower left", "lower middle", "lower right")
AGREE_DEG, AGREE_M = 0.7, 0.04  # two boards of ``mount`` differ by no more


class Refused(Exception):
    """No usable measurement; the message says what to change."""


def pictures(source: str) -> Iterator[np.ndarray]:
    """Grey pictures of an MJPEG stream, or of a folder or file of JPEGs."""
    if source.startswith(("http://", "https://")):
        parts = iter_parts(source, timeout=10.0)
    else:
        path = Path(source)
        files = sorted(path.glob("*.jpg")) if path.is_dir() else [path]
        if not files or not files[0].is_file():
            raise Refused(f"there is no JPEG in {source}")
        chosen = np.unique(np.linspace(0, len(files) - 1, min(len(files), MAX_PICTURES), dtype=int))
        parts = (files[i].read_bytes() for i in chosen)
    for jpeg in parts:
        grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if grey is not None:
            yield grey


def in_frame(corners: np.ndarray, size: tuple[int, int], frame: tuple[int, int]) -> np.ndarray:
    """Corners of a ``size`` picture in pixels of the frame, counted from its edge (OpenCV counts
    from the middle of the first pixel)."""
    if size != tuple(frame) and size[0] != size[1]:
        raise Refused(
            f"the pictures are {size[0]} x {size[1]}: neither the frame of {frame[0]} x {frame[1]} "
            "in the configuration nor its square stretch. Another size is another crop of the "
            "sensor: set camera.frame to what the camera service streams, or fix the camera"
        )
    return (corners.reshape(-1, 2) + 0.5) * np.divide(frame, size)


def board_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm / 1000.0)
    return grid


# --- the lens ------------------------------------------------------------------------------------


def collect(
    source: str, frame: tuple[int, int], pattern: tuple[int, int], wanted: int, why: Rejections
) -> list[np.ndarray]:
    """Boards (corners in pixels of the frame) that each show the lens something new."""
    boards: list[np.ndarray] = []
    for grey in pictures(source):
        corners = find_board(grey, pattern)
        if corners is None:
            why.add("no whole chessboard in the picture")
            continue
        here = in_frame(corners, (grey.shape[1], grey.shape[0]), frame)
        if not has_moved(here, boards, frame[0]):
            why.add("the board is where it already was: move or tilt it")
            continue
        boards.append(here.astype(np.float32))
        if source.startswith("http"):
            print(f"  {len(boards)} boards", flush=True)
            if len(boards) >= wanted and not empty_ninths(boards, frame):
                break
    return boards


def empty_ninths(boards: list[np.ndarray], frame: tuple[int, int]) -> list[str]:
    cells = np.floor(np.concatenate(boards) / np.divide(frame, 3)).astype(int).clip(0, 2)
    seen = {int(y * 3 + x) for x, y in cells}
    return [name for i, name in enumerate(NINTHS) if i not in seen]


def calibrate_lens(
    boards: list[np.ndarray], frame: tuple[int, int], grid: np.ndarray, wanted: int, max_rms: float
) -> tuple[Intrinsics, float]:
    problems = []
    if len(boards) < wanted:
        raise Refused(f"{len(boards)} usable boards, {wanted} needed")
    if empty := empty_ninths(boards, frame):
        problems.append(f"no board reached the {', '.join(empty)} of the picture")
    size, views = tuple(frame), [b.reshape(-1, 1, 2) for b in boards]
    rms, k, d, _, _ = cv2.calibrateCamera([grid] * len(boards), views, size, None, None)
    lens = Intrinsics(
        fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2], distortion=tuple(d.reshape(-1)[:5])
    )
    if not rms <= max_rms:
        problems.append(f"the boards fit only to {rms:.2f} px, {max_rms:g} allowed: hold it still")
    focal = focal_spread(views, grid, size, rms, k, d)
    if not focal <= FOCAL_SPREAD:
        problems.append(
            f"the focal length is only known to within {100 * focal:.1f} %: "
            "tilt the board about 30 degrees, both ways"
        )
    if folds := lens_error_px(lens, frame):
        problems.append(f"the distortion does not hold at the picture's edge ({folds:.1f} px off)")
    if problems:
        raise Refused("; ".join(problems))
    return lens, float(rms)


def lens_error_px(lens: Intrinsics, frame: tuple[int, int]) -> float:
    """How far the shared geometry's undistortion misses OpenCV's lens anywhere on the frame's
    edge, in pixels; 0 when it is under half a pixel."""
    side = np.linspace(0, 1, 21)
    edge = [(s, e) for s in side for e in (0, 1)] + [(e, s) for s in side for e in (0, 1)]
    camera = CameraConfig(
        frame=frame, intrinsics=lens, mount=Mount(height_m=1, pitch_down_deg=89.9)
    )
    straight_down = camera.model_copy(
        update={
            "mount": Mount.model_construct(**{**camera.mount.model_dump(), "pitch_down_deg": 90})
        }
    )
    ground = ground_points(np.array(edge), straight_down)  # 1 m below: the rays themselves
    rays = np.column_stack([-ground[:, 1], -ground[:, 0], np.ones(len(ground))])
    if np.isnan(rays).any():
        return float("inf")
    k = np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1]])
    back, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k, np.array(lens.distortion))
    worst = float(np.abs(back.reshape(-1, 2) - np.array(edge) * frame).max())
    return 0.0 if worst < 0.5 else worst


# --- the mount -----------------------------------------------------------------------------------


def measure_mount(
    corners: np.ndarray, lens: Intrinsics, grid: np.ndarray, ahead_m: float, left_m: float
) -> tuple[Mount, float]:
    """The camera's place from one board on the ground whose middle is at (ahead, left)."""
    k = np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1]])
    d = np.array(lens.distortion)
    middle = grid - grid.mean(axis=0)
    found, turn, move = cv2.solvePnP(middle, corners, k, d, flags=cv2.SOLVEPNP_IPPE)
    if not found:
        raise Refused("the board's position cannot be computed")
    turn, move = cv2.solvePnPRefineLM(middle, corners, k, d, turn, move)
    back, _ = cv2.projectPoints(middle, turn, move, k, d)
    error = float(np.sqrt(((back.reshape(-1, 2) - corners) ** 2).sum(axis=1).mean()))
    to_board = cv2.Rodrigues(turn)[0].T  # columns: the camera's right, down and forward axes
    eye = -to_board @ move.reshape(3)
    if eye[2] < 0:  # the board's own up points into the ground: turn it over
        flip = np.diag([1.0, -1.0, -1.0])
        to_board, eye = flip @ to_board, flip @ eye
    right, down, forward = to_board.T
    if abs(forward[0]) < abs(forward[1]):
        raise Refused("the board lies across: its long side must point straight ahead")
    if forward[0] < 0:  # the board has no front: ahead is where the camera looks
        half = np.diag([-1.0, -1.0, 1.0])
        right, down, forward, eye = half @ right, half @ down, half @ forward, half @ eye
    try:
        return (
            Mount(
                height_m=eye[2],
                pitch_down_deg=np.degrees(np.arcsin(-forward[2])),
                yaw_deg=np.degrees(np.arctan2(forward[1], forward[0])),
                roll_deg=np.degrees(np.arctan2(-right[2], -down[2])),
                forward_m=ahead_m + eye[0],
                left_m=left_m + eye[1],
            ),
            error,
        )
    except ValueError as exc:
        raise Refused(f"no camera on a mower stands like that: {exc}") from exc


def agree(mounts: list[Mount]) -> Mount:
    """Their mean; refused when they differ by more than a tape and a board can."""
    values = {name: [getattr(m, name) for m in mounts] for name in Mount.model_fields}
    apart = {
        name: max(v) - min(v)
        for name, v in values.items()
        if max(v) - min(v) > (AGREE_DEG if name.endswith("_deg") else AGREE_M)
    }
    if apart:
        told = ", ".join(f"{name} by {d:.2f}" for name, d in apart.items())
        raise Refused(
            f"the boards disagree: {told}. Measure both places again; each must lie flat on level "
            "ground, its long side straight ahead"
        )
    return Mount(**{name: sum(v) / len(v) for name, v in values.items()})


# --- the configuration ---------------------------------------------------------------------------


def write_camera(path: Path, key: str, values: dict) -> None:
    """``camera.<key>`` as one line of the file; every other line and comment stays."""
    text = path.read_text(encoding="utf-8")
    flow = yaml.safe_dump(values, default_flow_style=True, sort_keys=False, width=1000).strip()
    line = re.compile(rf"^(  {key}:\s*)(?:null|\{{.*?\}})", re.MULTILINE)
    updated, count = line.subn(lambda m: f"  {key}: {flow}", text)
    expected = yaml.safe_load(text)
    expected["camera"][key] = values
    if count != 1 or yaml.safe_load(updated) != expected:
        raise Refused(f"{path} has no single 'camera.{key}' line to write")
    path.write_text(updated, encoding="utf-8")


def rounded(model: Intrinsics | Mount) -> dict:
    return {
        key: [round(float(x), 6) for x in value] if isinstance(value, tuple) else round(value, 4)
        for key, value in model.model_dump().items()
    }


def run(a: argparse.Namespace) -> None:
    camera = CameraConfig(**(yaml.safe_load(a.config.read_text(encoding="utf-8"))["camera"]))
    pattern, grid = (a.cols, a.rows), board_points(a.cols, a.rows, a.square_mm)
    if a.command == "lens":
        why = Rejections()
        boards = collect(a.source, camera.frame, pattern, a.min_boards, why)
        print(why.report())
        lens, rms = calibrate_lens(boards, camera.frame, grid, a.min_boards, a.max_rms)
        write_camera(a.config, "intrinsics", rounded(lens))
        print(f"{len(boards)} boards fit to {rms:.2f} px; camera.intrinsics is in {a.config}")
        return
    if camera.intrinsics is None:
        raise Refused("the lens comes first: camera_calibrate.py lens")
    if len(a.board) < 2:
        raise Refused("give two boards at different places: --board twice")
    mounts = []
    for name, ahead, left in a.board:
        grey = next(pictures(name))
        corners = find_board(grey, pattern)
        if corners is None:
            raise Refused(f"{name} shows no whole chessboard")
        here = in_frame(corners, (grey.shape[1], grey.shape[0]), camera.frame)
        mount, error = measure_mount(here, camera.intrinsics, grid, float(ahead), float(left))
        if error > a.max_rms * 2:
            raise Refused(f"{name}: the board fits only to {error:.1f} px; is it flat?")
        print(f"  {name}: {rounded(mount)}")
        mounts.append(mount)
    write_camera(a.config, "mount", rounded(agree(mounts)))
    print(f"camera.mount is in {a.config}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    lens = sub.add_parser("lens", help="focal length, centre and distortion")
    lens.add_argument("source", help="a folder of JPEGs or an MJPEG stream")
    lens.add_argument("--min-boards", type=int, default=15)
    mount = sub.add_parser("mount", help="height, tilt and place on the mower")
    mount.add_argument(
        "--board", nargs=3, action="append", default=[], metavar=("PICTURE", "AHEAD_M", "LEFT_M")
    )
    for p in (lens, mount):
        p.add_argument("--config", type=Path, default=REPO / "config" / "cutline.yaml")
        p.add_argument("--cols", type=int, default=9, help="inner corners along the long side")
        p.add_argument("--rows", type=int, default=6)
        p.add_argument("--square-mm", type=float, default=25.0)
        p.add_argument("--max-rms", type=float, default=1.0, help="px of the frame")
    a = parser.parse_args(argv)
    try:
        run(a)
    except (Refused, OSError, ValueError) as exc:
        print(f"REFUSED: {exc}. Nothing written.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
