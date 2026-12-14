"""The yard-frame capture's skip and stop decisions (scripts/capture_yard_frames.py).

A parked mower must not fill the disk with copies of one picture, a moving one must not lose
frames, and the capture must stop for the reasons its docstring promises.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "capture_yard_frames.py"
SPEC = importlib.util.spec_from_file_location("capture_yard_frames", SCRIPT)
CAPTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAPTURE)


def scene(shift: int = 0, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """A 120x160 grey picture with structure; ``shift`` pans it, ``noise`` adds sensor noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:120, 0:160]
    base = 128 + 60 * np.sin((x + shift) / 9.0) * np.cos(y / 13.0) + 0.4 * (x + shift)
    return np.clip(base + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8)


def test_a_parked_mower_saves_one_frame_and_a_moving_one_keeps_saving():
    dedup = CAPTURE.Deduper(bits=4)
    first = CAPTURE.dhash(scene())
    assert dedup.verdict("picam", "f1", first) is None
    dedup.saved("picam", "f1", first)

    # The camera service hands out the same frame again: never saved twice.
    assert dedup.verdict("picam", "f1", first) == "same_frame"
    # A new frame of the same view with sensor noise: a duplicate of the saved one.
    parked = CAPTURE.dhash(scene(noise=2.0, seed=1))
    assert dedup.verdict("picam", "f2", parked) == "duplicate"
    # The mower moved: the view pans and the frame is kept.
    moved = CAPTURE.dhash(scene(shift=40))
    assert dedup.verdict("picam", "f3", moved) is None
    # Cameras are independent: the stereo eye's first frame is always kept.
    assert dedup.verdict("stereo_left", "s1", first) is None


def test_dhash_refuses_a_picture_smaller_than_its_grid():
    with pytest.raises(ValueError):
        CAPTURE.dhash(np.zeros((7, 9), np.uint8))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({}, None),
        ({"stopping": True}, "signal"),
        ({"elapsed_s": 1800.0}, "time"),
        ({"free_bytes": 4_000_000_000}, "disk_free"),
        ({"session_bytes": 20_000_000_000}, "session_size"),
        ({"silent_s": 60.0}, "camera_silent"),
    ],
)
def test_the_capture_stops_for_each_documented_reason(changes, reason):
    state = dict(
        elapsed_s=60.0,
        minutes=30.0,
        free_bytes=100_000_000_000,
        min_free_gb=5.0,
        session_bytes=1_000_000_000,
        max_gb=20.0,
        silent_s=0.5,
        give_up_s=60.0,
        stopping=False,
    )
    state.update(changes)
    assert CAPTURE.stop_reason(**state) == reason


def test_no_time_limit_when_minutes_is_zero():
    assert (
        CAPTURE.stop_reason(
            elapsed_s=10 * 3600.0,
            minutes=0.0,
            free_bytes=100_000_000_000,
            min_free_gb=5.0,
            session_bytes=0,
            max_gb=20.0,
            silent_s=0.0,
            give_up_s=60.0,
            stopping=False,
        )
        is None
    )
