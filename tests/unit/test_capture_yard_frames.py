"""The yard-frame capture's skip and stop decisions (scripts/capture_yard_frames.py).

A parked mower must not fill the disk with copies of one picture, a moving one must not lose
frames, and the capture must stop for the reasons its docstring promises.
"""

import importlib.util
import io
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from yard_perception.blind import LEFT_LENS_BLIND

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


def test_a_named_mowers_sessions_carry_its_name(tmp_path, monkeypatch):
    (tmp_path / "site.env").write_text("MOWER_NAME=back-yard\n")
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(tmp_path / "site.env"))
    camera = tmp_path / "camera.sock"
    camera.touch()
    args = ["--out-root", str(tmp_path / "frames"), "--socket", str(camera)]
    args += ["--give-up-s", "0", "--min-free-gb", "0", "--gps-url", "http://127.0.0.1:9/"]
    umask = os.umask(0o077)  # the capture sets its own for the whole process
    try:
        assert CAPTURE.main(args) == 1  # gives up on the first round: no camera needed
    finally:
        os.umask(umask)

    (session,) = (tmp_path / "frames").iterdir()
    assert session.name.startswith("back-yard-")
    assert json.loads((session / "session.json").read_text())["mower"] == "back-yard"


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


def test_a_camera_repeating_its_cached_frame_counts_as_silent():
    # The Pi camera's service hands back its last frame when the stream stops: same frame id.
    live = CAPTURE.Liveness(["picam", "stereo_left"], now=0.0)
    live.saw("picam", "f1", now=1.0)
    live.saw("stereo_left", "s1", now=1.0)
    for t in (30.0, 61.0, 90.0):
        live.saw("picam", "f1", now=t)  # cached: not new
        live.saw("stereo_left", f"s{int(t)}", now=t)  # the stereo pair keeps going
    assert live.silent_cameras(90.0, give_up_s=60.0) == ["picam"]
    assert live.silent_s(90.0) == 0.0  # one camera still produces, so the capture continues
    # Both stop producing: the give-up timer is no longer refreshed.
    assert live.silent_s(151.0) == 61.0


def test_session_directories_are_owner_only_and_never_reused(tmp_path):
    when = datetime(2026, 12, 14, 4, 30, tzinfo=UTC)
    first, root1 = CAPTURE.make_session_dir(tmp_path, when)
    second, root2 = CAPTURE.make_session_dir(tmp_path, when)  # same second
    assert (first, second) == ("20261214T043000Z", "20261214T043000Z-1")
    assert root1 != root2
    assert stat.S_IMODE(root1.stat().st_mode) == 0o700


def test_write_atomic_writes_owner_only_and_never_through_a_planted_path(tmp_path):
    target = tmp_path / "a.jpg"
    CAPTURE.write_atomic(target, b"one")
    assert target.read_bytes() == b"one"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jpg"]  # no temporary left

    # Something planted at the temporary name (a symlink to a victim) makes the write fail,
    # and the victim is untouched.
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep")
    (tmp_path / f".b.jpg.{os.getpid()}.part").symlink_to(victim)
    with pytest.raises(FileExistsError):
        CAPTURE.write_atomic(tmp_path / "b.jpg", b"attack")
    assert victim.read_bytes() == b"keep"


def test_a_response_without_a_fix_clears_the_position(monkeypatch):
    replies = iter(
        [
            {
                "last_reading": {
                    "latitude": 45.0,
                    "longitude": -93.0,
                    "rtk_status": "RTK_FIXED",
                    "accuracy_source": "assumed_rtk",
                    "correction_age_s": 1.0,
                }
            },
            {"last_reading": None},
        ]
    )

    def urlopen(url, timeout):
        return io.BytesIO(json.dumps(next(replies)).encode())

    monkeypatch.setattr(CAPTURE.urllib.request, "urlopen", urlopen)
    gps = CAPTURE.Gps("http://gps")
    gps.poll_once()
    fix, age = gps.snapshot()
    assert fix["rtk_status"] == "RTK_FIXED" and fix["correction_age_s"] == 1.0  # kept whole
    gps.poll_once()
    assert gps.snapshot() == (None, None)


def test_error_causes_are_counted_and_bounded():
    table: dict[str, int] = {}
    for _ in range(3):
        CAPTURE.count(table, "stereo: camera inactive", limit=2)
    CAPTURE.count(table, "picam: no JPEG frame", limit=2)
    CAPTURE.count(table, "picam: timed out", limit=2)  # a third distinct cause
    assert table == {"stereo: camera inactive": 3, "picam: no JPEG frame": 1, "other": 1}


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


def test_a_covered_left_lens_is_said_at_once_and_only_once(tmp_path, monkeypatch, capsys):
    """Whoever drives must hear it at the start, not from the pictures afterwards.

    A yard that gets brighter to the right and plain black have the same hash: the black pictures
    are skipped as copies of the yard, and must be reported all the same.
    """
    cv2 = pytest.importorskip("cv2")
    yard = np.tile(np.linspace(0, 255, 1280).astype(np.uint8), (960, 1))
    noise = np.random.default_rng(1).integers(0, 8, (960, 1280)).astype(np.uint8)
    black = np.full((960, 1280), 3, np.uint8)
    pictures = iter([yard, black, black, noise, scene(0), scene(40)])
    number = iter(range(100))

    async def fetch(sock, cameras, quality):
        picture = next(pictures, None)
        if picture is None:
            return [], ["stereo: no frame"]
        jpeg = cv2.imencode(".jpg", picture)[1].tobytes()
        return [{"camera": "stereo_left", "frame_id": str(next(number)), "jpeg": jpeg}], []

    monkeypatch.setattr(CAPTURE, "fetch", fetch)
    camera = tmp_path / "camera.sock"
    camera.touch()
    args = ["--out-root", str(tmp_path / "frames"), "--socket", str(camera), "--minutes", "0.01"]
    args += ["--cameras", "stereo_left", "--interval", "0.02"]
    args += ["--min-free-gb", "0", "--gps-url", "http://127.0.0.1:9/"]
    umask = os.umask(0o077)
    try:
        assert CAPTURE.main(args) == 0
    finally:
        os.umask(umask)

    assert capsys.readouterr().out.count(LEFT_LENS_BLIND) == 1
    (session,) = (tmp_path / "frames").iterdir()
    record = json.loads((session / "session.json").read_text())
    assert record["skipped"] == {"stereo_left:duplicate": 2}
    assert record["errors"][LEFT_LENS_BLIND] == 3
