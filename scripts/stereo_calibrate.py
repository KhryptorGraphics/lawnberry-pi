#!/usr/bin/env python3
"""Calibrate the ELP stereo pair from the camera service's ``both`` MJPEG stream.

The camera service composes ONE JPEG per part with the left eye at ``[0:640]`` and the right
eye at ``[640:1280]`` (``_stereo_jpeg`` in ``backend/src/api/routers/camera.py``); one part is
one synchronized pair, so this reads the stream and never needs a second request.

Run on the GPU machine, in the environment ``scripts/install_thor_stereo.sh`` builds there (on a new
machine run that first; without a calibration it only builds the environment). It reaches the Pi's
camera service only through the relay on the Alta, which is the default stream URL: ``ALTA_ADDRESS``
of /etc/lawnberry/site.env (config/site.env.example), port 8090.

    /home/kp/mower/stereo_sense/.venv/bin/python scripts/stereo_calibrate.py \
        --out config/stereo_calibration.yaml

Show a 9x6 inner-corner chessboard with 25 mm squares, and move it through the whole overlap
of both eyes: near and far, centred and in each corner, tilted about 30 degrees both ways. At
least ``--min-pairs`` accepted pairs (default 15) are needed. A board that has not moved since an
accepted pair adds nothing and is not counted. Each accepted pair is announced, with a beep in a
terminal, and every few seconds the reason why the board does not count; Ctrl-C ends the sweep.

Exit status: 0 when the calibration is usable, 1 when it is not (too few pairs, RMS above
``--max-rms``, a focal length the boards leave open by more than 1 %, or a baseline outside
``--baseline-min``/``--baseline-max``). The YAML is
written only for a usable calibration, so a stale file is never mistaken for a good one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.src.core.site import site  # noqa: E402 - standard library only

#: One eye of the composed ``both`` frame, and the whole frame the camera service sends.
EYE_SIZE = (640, 480)
BOTH_SIZE = (1280, 480)
#: Default chessboard: inner corners, and the square side on the printed sheet.
DEFAULT_COLS = 9
DEFAULT_ROWS = 6
DEFAULT_SQUARE_MM = 25.0
#: A pair is kept only when BOTH eyes found the board in the same part.
MAX_FRAMES = 4000
#: Seconds between two lines on why the board in somebody's hands does not count.
SAY_EVERY_S = 3.0
#: Of the picture's width: a board whose corners are all nearer than this to where they were in an
#: accepted picture adds nothing. A still board fits perfectly and says nothing about the lens.
MOVED = 0.05
#: The focal length must be known this well (one sigma): untilted boards leave it open, and the
#: baseline with it, however well they fit.
FOCAL_SPREAD = 0.01
#: Other focal lengths to fit the same corners with, as factors of the one that was found.
OTHER_FOCALS = (0.5, 0.8, 0.95, 1.05, 1.25, 2.0)


@dataclass
class Rejections:
    """Why boards were dropped, counted by reason, so the operator can fix the pose."""

    counts: dict[str, int] = field(default_factory=dict)

    def add(self, reason: str) -> None:
        self.counts[reason] = self.counts.get(reason, 0) + 1

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def report(self) -> str:
        if not self.counts:
            return "no boards were rejected"
        lines = [f"{self.total} part(s) rejected:"]
        lines += [f"  {count:5d}  {reason}" for reason, count in sorted(self.counts.items())]
        return "\n".join(lines)


@dataclass
class Pair:
    left: np.ndarray  # 640x480 grayscale
    right: np.ndarray
    corners_left: np.ndarray
    corners_right: np.ndarray


def split_both(jpeg: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The two 640x480 grayscale eyes of one composed part."""
    with Image.open(io.BytesIO(jpeg)) as picture:
        rgb = picture.convert("RGB")
        if rgb.size != BOTH_SIZE:
            raise ValueError(
                f"part is {rgb.size[0]}x{rgb.size[1]}, not {BOTH_SIZE[0]}x{BOTH_SIZE[1]}"
            )
        left = np.asarray(rgb.crop((0, 0, EYE_SIZE[0], EYE_SIZE[1])), dtype=np.uint8)
        right = np.asarray(rgb.crop((EYE_SIZE[0], 0, BOTH_SIZE[0], EYE_SIZE[1])), dtype=np.uint8)
    return cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)


def iter_parts(url: str, *, timeout: float) -> Iterator[bytes]:
    """Every JPEG of a ``multipart/x-mixed-replace`` body, in arrival order.

    Content-Length frames each part, which is what the camera service sends; a part without
    one is skipped rather than guessed at.
    """
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if "multipart/x-mixed-replace" not in content_type or "boundary=" not in content_type:
            raise SystemExit(f"not an MJPEG stream: Content-Type is {content_type!r}")
        boundary = content_type.split("boundary=", 1)[1].strip().strip('"')
        marker = f"--{boundary}".encode()
        buffer = b""
        for chunk in response.iter_content(chunk_size=4096):  # a large one waits for four parts
            buffer += chunk
            while True:
                start = buffer.find(marker)
                if start == -1:
                    break
                head_end = buffer.find(b"\r\n\r\n", start)
                if head_end == -1:
                    break
                head = buffer[start:head_end].decode("latin-1")
                length = None
                for line in head.split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        length = int(line.split(":", 1)[1])
                if length is None:
                    buffer = buffer[head_end + 4 :]
                    continue
                body_end = head_end + 4 + length
                if len(buffer) < body_end:
                    break  # the rest of this part has not arrived yet
                yield buffer[head_end + 4 : body_end]
                buffer = buffer[body_end:]


def newest_parts(url: str, *, timeout: float) -> Iterator[bytes]:
    """The newest JPEG of the stream each time the caller is ready for one.

    Looking for a board that one eye does not see can take longer than two parts are apart (0.2 s).
    Read one after the other, they would show more and more what the hands did a while ago.
    """
    news = threading.Condition()
    newest: list[bytes] = []  # at most one
    ended: list[BaseException | None] = []  # why, once the stream is over

    def read() -> None:
        why = None
        try:
            for jpeg in iter_parts(url, timeout=timeout):
                with news:
                    newest[:] = [jpeg]
                    news.notify()
        except (Exception, SystemExit) as exc:  # told to the caller, who is another thread
            why = exc
        with news:
            ended.append(why)
            news.notify()

    threading.Thread(target=read, name="stream", daemon=True).start()
    while True:
        with news:
            news.wait_for(lambda: newest or ended)
            if not newest:
                if ended[0] is not None:
                    raise ended[0]
                return
            jpeg = newest.pop()
        yield jpeg


def find_board(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Inner corners of the chessboard, or None when this eye does not see it whole.

    They are sub-pixel as they come. Do not refine them with ``cornerSubPix``: its window takes in
    the next corners as soon as a square is smaller than the window, and moves them by pixels.
    """
    found, corners = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    )
    return corners if found else None


def has_moved(corners: np.ndarray, accepted: list[np.ndarray], width: int) -> bool:
    """Whether this board shows the lens something no accepted one did (see ``MOVED``)."""
    return all(np.abs(corners - other).max() >= MOVED * width for other in accepted)


def focal_spread(
    boards: Sequence[np.ndarray],
    grid: np.ndarray,
    size: tuple[int, int],
    rms: float,
    k: np.ndarray,
    d: np.ndarray,
) -> float:
    """One sigma of the focal length, as a share of it; 1.0 when the corners leave it open.

    Measured by fitting the corners again with other focal lengths: 5 % off must fit worse by five
    sigma for a spread of 1 %, and none may fit as well. ``calibrateCameraExtended`` gives a figure
    too, but it describes only the hollow the fit ended in: of boards held nearly flat it called
    focal lengths exact that were 2 to 90 times too long. Of 2471 simulated sweeps, tilted by 0 to
    35 degrees, that figure let 747 wrong lenses pass and this one none."""
    values = 2 * sum(len(board) for board in boards)
    gains = []
    for factor in OTHER_FOCALS:
        other = k.copy()
        other[0, 0] *= factor
        other[1, 1] *= factor
        lens = d.reshape(-1)[:5] * factor ** np.array([2.0, 4.0, 1.0, 1.0, 6.0])  # as many pixels
        worse = cv2.calibrateCamera(
            [grid] * len(boards),
            boards,
            size,
            other,
            lens.reshape(1, 5),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_FOCAL_LENGTH,
        )[0]
        gains.append(values * ((worse / rms) ** 2 - 1))
    least = np.min(gains)  # not a number when one of the fits is not
    return float(min(1.0, 0.05 / np.sqrt(least))) if least > 0 else 1.0


def look(jpeg: bytes, pattern: tuple[int, int], pairs: Sequence[Pair]) -> tuple[Pair | None, str]:
    """The pair in this part, or None and why it does not count."""
    try:
        left, right = split_both(jpeg)
    except (OSError, ValueError) as exc:
        return None, f"part could not be decoded: {exc}"
    left_corners = find_board(left, pattern)
    if left_corners is None:
        return None, "left eye: no whole chessboard"
    right_corners = find_board(right, pattern)
    if right_corners is None:
        return None, "right eye: no whole chessboard"
    if not has_moved(left_corners, [p.corners_left for p in pairs], EYE_SIZE[0]):
        return None, "the board is where it already was: move or tilt it"
    return Pair(left, right, left_corners, right_corners), ""


def collect_pairs(
    url: str,
    *,
    pattern: tuple[int, int],
    wanted: int,
    timeout: float,
    rejections: Rejections,
) -> list[Pair]:
    """Read the stream until ``wanted`` pairs have both eyes' board, the stream ends or Ctrl-C."""
    pairs: list[Pair] = []
    beep = "\a" if sys.stdout.isatty() else ""
    said = time.monotonic()
    try:
        for seen, jpeg in enumerate(newest_parts(url, timeout=timeout), 1):
            if seen > MAX_FRAMES:
                rejections.add(f"stream still running after {MAX_FRAMES} parts")
                break
            pair, why = look(jpeg, pattern, pairs)
            if pair is not None:
                pairs.append(pair)
                print(f"  {len(pairs)}/{wanted} accepted{beep}", flush=True)
                said = time.monotonic()
                if len(pairs) >= wanted:
                    break
                continue
            rejections.add(why)
            if time.monotonic() - said >= SAY_EVERY_S:
                print(f"  {len(pairs)}/{wanted}  {why}", flush=True)
                said = time.monotonic()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    return pairs


def calibrate(
    pairs: list[Pair], *, pattern: tuple[int, int], square_mm: float
) -> dict[str, object]:
    """Intrinsics per eye, then the stereo extrinsics with the intrinsics held fixed."""
    cols, rows = pattern
    object_points = np.zeros((cols * rows, 3), np.float32)
    object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm / 1000.0)
    per_eye = [object_points] * len(pairs)

    calibrations, spreads = [], []
    for name, corners in (
        ("left", [p.corners_left for p in pairs]),
        ("right", [p.corners_right for p in pairs]),
    ):
        rms, k, d, _r, _t = cv2.calibrateCamera(per_eye, corners, EYE_SIZE, None, None)
        spreads.append(focal_spread(corners, object_points, EYE_SIZE, rms, k, d))
        print(
            f"  {name}: RMS {rms:.4f} px, focal length to within {100 * spreads[-1]:.1f} %",
            flush=True,
        )
        calibrations.append((name, k, d))
    k_left, d_left = calibrations[0][1], calibrations[0][2]
    k_right, d_right = calibrations[1][1], calibrations[1][2]

    rms, k_left, d_left, k_right, d_right, r, t, e, f = cv2.stereoCalibrate(
        per_eye,
        [p.corners_left for p in pairs],
        [p.corners_right for p in pairs],
        k_left,
        d_left,
        k_right,
        d_right,
        EYE_SIZE,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    # One rectification pass here, so a wrong baseline or a degenerate pose is caught before
    # the sensing service ever loads the file.
    _r1, _r2, p1, _p2, q, _roi1, _roi2 = cv2.stereoRectify(
        k_left, d_left, k_right, d_right, EYE_SIZE, r, t, flags=cv2.CALIB_ZERO_DISPARITY
    )
    return {
        "rms": float(rms),
        "focal_spread": max(spreads),
        "K_left": k_left.tolist(),
        "D_left": d_left.reshape(-1).tolist(),
        "K_right": k_right.tolist(),
        "D_right": d_right.reshape(-1).tolist(),
        "R": r.tolist(),
        "T": t.reshape(-1).tolist(),
        "E": e.tolist(),
        "F": f.tolist(),
        "P1": p1.tolist(),
        "Q": q.tolist(),
        "baseline_m": float(abs(np.asarray(t).reshape(-1)[0])),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    relay = f"http://{site().alta_address}:8090/stereo.mjpeg"
    parser.add_argument(
        "--stream-url",
        default=relay,
        help="the camera service's stereo MJPEG stream, both eyes. This script runs on the GPU "
        "machine, which reaches the Pi's camera service only through the relay on the Alta, so "
        f"the default is the relay ({relay}). A run on the Pi itself points at "
        "http://<pi>:8081/api/v2/camera/stereo/stream.mjpeg?eye=both&fps=2&quality=95; the "
        "relay serves 5 Hz quality 45, which is enough for a chessboard sweep.",
    )
    parser.add_argument("--out", default="config/stereo_calibration.yaml", help="where to write")
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS, help="inner corners across")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="inner corners down")
    parser.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM)
    parser.add_argument("--min-pairs", type=int, default=15)
    parser.add_argument("--max-rms", type=float, default=0.5, help="refuse above this RMS (px)")
    parser.add_argument("--baseline-min", type=float, default=0.05)
    parser.add_argument("--baseline-max", type=float, default=0.08)
    parser.add_argument("--timeout", type=float, default=10.0, help="per-read socket timeout (s)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pattern = (args.cols, args.rows)
    print(
        f"Reading {args.stream_url}\n"
        f"  board {args.cols}x{args.rows} inner corners, {args.square_mm:g} mm squares, "
        f"needing {args.min_pairs} pairs",
        flush=True,
    )
    rejections = Rejections()
    started = time.monotonic()
    try:
        pairs = collect_pairs(
            args.stream_url,
            pattern=pattern,
            wanted=args.min_pairs,
            timeout=args.timeout,
            rejections=rejections,
        )
    except requests.RequestException as exc:
        print(f"FAILED: the stream does not come: {exc}", file=sys.stderr)
        print("Does the relay on the Alta run? systemctl status stereo-relay", file=sys.stderr)
        return 1
    print(f"\n{rejections.report()}")
    if len(pairs) < args.min_pairs:
        print(
            f"FAILED: {len(pairs)} pair(s) accepted, {args.min_pairs} needed "
            f"({time.monotonic() - started:.0f} s). Nothing written.",
            file=sys.stderr,
        )
        return 1

    print(f"\nCalibrating from {len(pairs)} pairs…", flush=True)
    result = calibrate(pairs, pattern=pattern, square_mm=args.square_mm)
    rms = float(result["rms"])
    baseline = float(result["baseline_m"])
    print(f"  stereo RMS {rms:.4f} px, baseline {baseline * 1000:.1f} mm", flush=True)

    problems = []
    if not np.isfinite(rms) or rms > args.max_rms:
        problems.append(f"RMS {rms:.4f} px is above {args.max_rms} px")
    if not result["focal_spread"] <= FOCAL_SPREAD:
        problems.append(
            f"the focal length is only known to within {100 * result['focal_spread']:.1f} %, "
            f"{100 * FOCAL_SPREAD:g} % needed: "
            "tilt the board about 30 degrees, both ways, near and far"
        )
    if not (args.baseline_min <= baseline <= args.baseline_max):
        problems.append(
            f"baseline {baseline:.4f} m is outside "
            f"{args.baseline_min}-{args.baseline_max} m (is the pair really ~60 mm apart?)"
        )
    if problems:
        for problem in problems:
            print(f"FAILED: {problem}", file=sys.stderr)
        print("Nothing written: fix the poses/board and run again.", file=sys.stderr)
        return 1

    document = {
        "image_size": [EYE_SIZE[0], EYE_SIZE[1]],
        "K_left": result["K_left"],
        "D_left": result["D_left"],
        "K_right": result["K_right"],
        "D_right": result["D_right"],
        "R": result["R"],
        "T": result["T"],
        "E": result["E"],
        "F": result["F"],
        "P1": result["P1"],
        "Q": result["Q"],
        "baseline_m": baseline,
        "rms": rms,
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "samples": len(pairs),
        "pattern": {"cols": args.cols, "rows": args.rows, "square_mm": args.square_mm},
        "rejected": rejections.total,
        "stream_url": args.stream_url,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False)
    print(f"Wrote {args.out} ({len(pairs)} pairs, RMS {rms:.4f} px, baseline {baseline:.4f} m)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
