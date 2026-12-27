"""The Thor's sensing loop: what it reports about depth, its model, and what it drops.

Behaviours the Pi depends on are pinned here:

* ``depth_valid`` needs a grid that can hold an obstacle (``obstacles.min_cells: 2``), not
  merely one valid cell;
* ``model`` names the file the detector actually loaded, so the Pi's detector card cannot
  claim a model this host is not running;
* the detector never holds up the depth, not while its card session loads either, and unless it
  is ``live`` it says why instead of reporting that it saw nothing;
* a live detector that had to leave the card says why, and an idle one gives the card back;
* a frame that arrives too late to be worth a result is dropped before the depth work, so the
  HaLow budget is not spent posting a result the Pi will refuse.

``StereoSense`` is mostly built through ``__new__`` here: the real constructor needs a
calibration file, which most of these tests are not about.
"""

from __future__ import annotations

import functools
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from backend.src.models.thor_stereo import ThorStereoResult  # noqa: E402
from gpu_host.card import CardError  # noqa: E402
from tests.unit._onnx_fake import FreeMemory, card_runtime, onnxruntime, write_model  # noqa: E402
from thor.stereo_sense import detector as detector_module  # noqa: E402
from thor.stereo_sense import service as sense_module  # noqa: E402
from thor.stereo_sense.config import Mount, SemanticSettings, ServiceConfig  # noqa: E402
from thor.stereo_sense.detector import Detection, OnnxDetector  # noqa: E402
from thor.stereo_sense.service import (  # noqa: E402
    MAX_FRAME_LATENESS_MS,
    MAX_LATE_STREAK,
    DetectorFeed,
    StereoSense,
)


class FakeDepth:
    """``StereoDepth``'s surface: a grid the test chooses."""

    intrinsics = object()
    to_rectified = None

    def __init__(self, grid):
        self.grid = grid

    def compute(self, left, right):  # noqa: ARG002 - the grid is the answer
        return SimpleNamespace(grid_mm=self.grid)


class QuietFeed:
    """A live detector that sees nothing."""

    def offer(self, image):
        return SimpleNamespace(grid_mm=None)

    def newest(self, to_rectified):
        return [], "live", None


#: "the caller did not ask": a quiet detector, so `feed=None` can mean "none".
_QUIET = object()


def make_sense(grid, *, feed=_QUIET):
    sense = StereoSense.__new__(StereoSense)
    sense.config = SimpleNamespace(
        relay=SimpleNamespace(
            stream_url="http://relay/stereo.mjpeg",
            timeout_s=1.0,
            retry_s=1.0,
            log_every_s=10.0,
            result_url="http://relay/detections",
            result_timeout_s=1.0,
        ),
        semantic=SimpleNamespace(model_path="/home/kp/mower/stereo_sense/models/yard.onnx"),
        mount=Mount(height_m=1.5, pitch_down_deg=25.0, front_edge_m=2.1),
        obstacles=object(),
    )
    sense.depth = FakeDepth(grid)
    sense.feed = QuietFeed() if feed is _QUIET else feed
    sense.semantic_error = None if sense.feed else "disabled in the config"
    sense.calibration_id = "deadbeef"
    sense.boot_id = 7
    sense.seq = 0
    sense.sent = 0
    sense.failed = 0
    sense.skipped_late = 0
    sense.skipped_unstamped = 0
    sense._unstamped_log_at = 0.0
    sense._late_streak = 0
    sense.last_status = None
    sense._clock_offset_ms = None
    sense._late_log_at = 0.0
    return sense


@pytest.fixture(autouse=True)
def no_obstacles(monkeypatch):
    """The obstacle geometry is tested in ``test_thor_stereo_depth.py``; here it returns none."""
    monkeypatch.setattr(sense_module, "obstacles", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        sense_module.cv2, "imdecode", lambda *args, **kwargs: np.zeros((480, 1280, 3), np.uint8)
    )


def test_a_single_valid_cell_is_not_usable_depth():
    """One cell cannot form an obstacle (obstacles.min_cells: 2), whatever the share is."""
    grid = np.zeros((1, 1), dtype=np.float32)
    grid[0, 0] = 1200.0
    assert make_sense(grid).process("f1", 1000, b"")["depth_valid"] is False


def test_two_valid_cells_are_usable_depth_in_a_tiny_grid():
    grid = np.zeros((1, 2), dtype=np.float32)
    grid[0, :] = 1200.0
    assert make_sense(grid).process("f1", 1000, b"")["depth_valid"] is True


def test_the_model_is_the_file_that_was_loaded():
    grid = np.zeros((24, 32), dtype=np.float32)
    assert make_sense(grid).process("f1", 1000, b"")["model"] == "yard.onnx"


def test_without_a_detector_the_result_says_off_and_why():
    grid = np.zeros((24, 32), dtype=np.float32)
    result = make_sense(grid, feed=None).process("f1", 1000, b"")
    assert result["model"] is None
    assert result["detections"] == []
    assert result["detector"] == {"state": "off", "reason": "disabled in the config"}


def test_a_reason_longer_than_the_pi_takes_is_cut_and_the_result_accepted():
    sense = make_sense(np.zeros((24, 32), dtype=np.float32), feed=None)
    sense.semantic_error = "x" * 900
    result = sense.process("f1", 1000, b"")

    assert len(result["detector"]["reason"]) == 200
    assert ThorStereoResult.model_validate_json(json.dumps(result)).detector.state == "off"


class StoppableDetector:
    """One box per picture, only once the test lets it go; remembers what it was given."""

    note = None
    on_card = False

    def __init__(self):
        self.go = threading.Event()
        self.seen = []
        self.fail = None

    def boxes(self, image):
        self.go.wait(5.0)
        self.seen.append(image)
        if self.fail:
            raise self.fail
        return [Detection(0, 0.9, (0.4, 0.4, 0.6, 0.9))]

    def label(self, class_id):
        return "person"


def _until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


@pytest.fixture
def stoppable():
    detector = StoppableDetector()
    feed = DetectorFeed(detector, rate_hz=30.0, max_age_s=5.0)
    yield detector, feed
    detector.go.set()
    feed.close()


def test_the_depth_does_not_wait_for_the_detector(stoppable):
    detector, feed = stoppable
    sense = make_sense(np.full((24, 32), 2000.0, dtype=np.float32), feed=feed)

    first = sense.process("f1", 1000, b"")  # returns while the detector is held

    assert first["depth_valid"] is True
    assert first["detections"] == []
    assert first["detector"] == {"state": "down", "reason": "no picture detected yet"}


def test_boxes_are_ranged_in_the_grid_of_their_own_picture(stoppable):
    detector, feed = stoppable
    sense = make_sense(np.full((24, 32), 2000.0, dtype=np.float32), feed=feed)
    sense.process("f1", 1000, b"")
    detector.go.set()
    _until(lambda: feed._done is not None)
    detector.go.clear()

    sense.depth = FakeDepth(np.full((24, 32), 3000.0, dtype=np.float32))
    result = sense.process("f2", 1200, b"")

    assert result["detector"] == {"state": "live", "reason": None}
    (found,) = result["detections"]
    assert (found["label"], found["distance_m"]) == ("person", 2.0)
    assert ThorStereoResult.model_validate_json(json.dumps(result)).detections


def test_old_detections_are_stale_not_reported(stoppable):
    detector, feed = stoppable
    feed.max_age_s = 0.05
    sense = make_sense(np.full((24, 32), 2000.0, dtype=np.float32), feed=feed)
    detector.go.set()
    sense.process("f1", 1000, b"")
    _until(lambda: feed._done is not None)
    detector.go.clear()
    time.sleep(0.1)

    result = sense.process("f2", 1200, b"")

    assert result["detections"] == []
    assert result["detector"]["state"] == "stale"
    assert "old (limit 0.05 s)" in result["detector"]["reason"]


@pytest.mark.parametrize(
    ("fail", "reason"),
    [
        (RuntimeError("bad tensor"), "the detector failed: bad tensor"),
        # semantic.device "gpu" without its card: the card's reason, as it is.
        (CardError("no card: the card is out of memory"), "no card: the card is out of memory"),
    ],
)
def test_a_detector_that_fails_is_down_and_says_why(stoppable, fail, reason):
    detector, feed = stoppable
    detector.fail = fail
    detector.go.set()
    sense = make_sense(np.zeros((24, 32), dtype=np.float32), feed=feed)
    sense.process("f1", 1000, b"")
    _until(lambda: feed._failed is not None)

    result = sense.process("f2", 1200, b"")

    assert result["detections"] == []
    assert result["detector"] == {"state": "down", "reason": reason}


def test_a_live_detector_off_the_card_says_why(stoppable):
    detector, feed = stoppable
    detector.note = "on the processor: 552 MiB of the card are free, 1500 needed"
    detector.go.set()
    sense = make_sense(np.full((24, 32), 2000.0, dtype=np.float32), feed=feed)
    sense.process("f1", 1000, b"")
    _until(lambda: feed._done is not None)

    result = sense.process("f2", 1200, b"")

    assert result["detector"] == {"state": "live", "reason": detector.note}
    assert result["detections"]
    assert ThorStereoResult.model_validate_json(json.dumps(result)).detector.state == "live"


class CardHolder:
    """A detector that takes the card with its first picture and gives it back on release."""

    note = None

    def __init__(self):
        self.on_card = False
        self.taken = 0
        self.released = threading.Event()

    def boxes(self, image):
        if not self.on_card:
            self.taken += 1
            self.on_card = True
        return []

    def release(self):
        self.on_card = False
        self.released.set()


def test_without_pictures_the_card_is_given_back_and_taken_again():
    detector = CardHolder()
    feed = DetectorFeed(detector, rate_hz=30.0, max_age_s=5.0, idle_release_s=0.01)
    try:
        feed.offer("p1")
        assert detector.released.wait(5.0)
        feed.offer("p2")
        _until(lambda: detector.taken == 2)
    finally:
        feed.close()


def test_the_depth_is_not_delayed_while_the_card_loads(tmp_path, monkeypatch):
    """A card session takes seconds to load: it loads in a process of its own."""
    names = ["person", "pet"]
    ort = onnxruntime([], names=names)
    monkeypatch.setattr(detector_module, "load_onnxruntime", lambda: ort)
    gate, pid_file = tmp_path / "loaded", tmp_path / "pid"
    runtime = functools.partial(card_runtime, [], gate=str(gate), pid_file=str(pid_file))
    memory = FreeMemory(30_000)
    detector = OnnxDetector(
        write_model(tmp_path, names),
        card=memory,
        card_session=functools.partial(detector_module.CardSession, runtime=runtime),
        own_free=memory.own,
    )
    feed = DetectorFeed(detector, rate_hz=30.0, max_age_s=5.0)
    sense = make_sense(np.full((24, 32), 2000.0, dtype=np.float32), feed=feed)
    try:
        sense.process("f1", 1000, b"")
        _until(pid_file.exists, timeout=60.0)  # the card's process is loading

        result = sense.process("f2", 1200, b"")

        assert result["depth_valid"] is True
        assert result["detector"] == {"state": "down", "reason": "no picture detected yet"}
        gate.touch()
        _until(lambda: feed._done is not None, timeout=60.0)
        assert sense.process("f3", 1400, b"")["detector"] == {"state": "live", "reason": None}
    finally:
        gate.touch()
        feed.close()
        detector.release()


def test_a_slow_detector_skips_to_the_newest_picture():
    detector = StoppableDetector()
    detector.go.set()
    feed = DetectorFeed(detector, rate_hz=2.0, max_age_s=5.0)
    try:
        feed.offer("p1")
        _until(lambda: detector.seen == ["p1"])
        for name in ("p2", "p3", "p4"):
            feed.offer(name)
        _until(lambda: len(detector.seen) == 2)
        assert detector.seen == ["p1", "p4"]
    finally:
        feed.close()


def test_the_process_exits_only_after_the_running_detection(tmp_path):
    """A thread still inside a runtime's C++ when the interpreter exits aborts the process."""
    marker = tmp_path / "finished"
    script = f"""
import time
from thor.stereo_sense.service import DetectorFeed

class Slow:
    note = None
    on_card = False

    def boxes(self, image):
        time.sleep(0.5)
        open({str(marker)!r}, "w").close()
        return []

feed = DetectorFeed(Slow(), rate_hz=10, max_age_s=1)
feed.offer("picture")
time.sleep(0.1)
"""
    repo = Path(__file__).resolve().parents[2]

    done = subprocess.run(
        [sys.executable, "-c", script], cwd=repo, timeout=120, capture_output=True, text=True
    )

    assert done.returncode == 0, done.stderr
    assert marker.exists()


def test_a_broken_model_leaves_the_depth_running(tmp_path, monkeypatch):
    k = [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]]
    calibration = tmp_path / "stereo_calibration.yaml"
    calibration.write_text(
        json.dumps(  # JSON is YAML
            {
                "image_size": [640, 480],
                "K_left": k,
                "D_left": [0.0] * 5,
                "K_right": k,
                "D_right": [0.0] * 5,
                "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "T": [-0.06, 0.0, 0.0],
            }
        )
    )
    monkeypatch.undo()  # the real obstacles and imdecode
    sense = StereoSense(
        ServiceConfig(
            calibration_file=str(calibration),
            semantic=SemanticSettings(model_path=str(tmp_path / "gone.onnx")),
        )
    )
    ok, jpeg = sense_module.cv2.imencode(".jpg", np.zeros((480, 1280, 3), np.uint8))

    result = sense.process("f1", 1000, jpeg.tobytes())

    assert len(result["depth_grid"]["mm"]) == 768
    assert result["detector"]["state"] == "off"
    assert "gone.onnx does not exist" in result["detector"]["reason"]


def test_the_result_says_which_mount_it_was_made_with():
    """The Pi believes a distance only when these are its own numbers."""
    grid = np.zeros((24, 32), dtype=np.float32)
    assert make_sense(grid).process("f1", 1000, b"")["mount"] == {
        "height_m": 1.5,
        "pitch_down_deg": 25.0,
        "yaw_deg": 0.0,
        "forward_offset_m": 0.0,
        "right_offset_m": 0.0,
        "front_edge_m": 2.1,
    }


def test_a_late_frame_is_dropped_before_the_depth_work(monkeypatch):
    """The Pi refuses a result older than 2 s, so a frame already 2 s late is not processed."""
    sense = make_sense(np.zeros((24, 32), dtype=np.float32))
    processed: list[str] = []
    monkeypatch.setattr(
        sense, "process", lambda frame_id, mono, jpeg: processed.append(frame_id) or {}
    )
    monkeypatch.setattr(sense, "post", lambda payload: 200)

    # The Pi's stamps are its own clock and this host's is a different epoch, so only the
    # change matters: f1 and f2 arrive 1 s apart on both clocks (offset 4 s, never late), while
    # f3 is pulled 3 s after f2 for a 1 s stamp - 2 s of backlog, which is past the threshold.
    stamps = [("f1", 5_000_000, b""), ("f2", 6_000_000, b""), ("f3", 7_000_000, b"")]
    monkeypatch.setattr(sense_module, "iter_frames", lambda *a, **k: iter(stamps))
    clock = iter([9_000_000, 10_000_000, 13_000_000])
    monkeypatch.setitem(sense_module.__dict__, "monotonic_ms", lambda: next(clock))

    sense.stream_once()

    assert processed == ["f1", "f2"]
    assert sense.skipped_late == 1
    assert sense.sent == 2


def test_a_part_without_the_pis_stamp_is_dropped_and_counted(monkeypatch):
    """This host's clock is not the Pi's: a result stamped with it could look current there."""
    sense = make_sense(np.zeros((24, 32), dtype=np.float32))
    processed: list[str] = []
    monkeypatch.setattr(
        sense, "process", lambda frame_id, mono, jpeg: processed.append(frame_id) or {}
    )
    monkeypatch.setattr(sense, "post", lambda payload: 200)
    stamps = [("f1", None, b""), ("f2", 6_000_000, b""), ("f3", None, b"")]
    monkeypatch.setattr(sense_module, "iter_frames", lambda *a, **k: iter(stamps))

    sense.stream_once()

    assert processed == ["f2"]
    assert (sense.skipped_unstamped, sense.skipped_late, sense.sent) == (2, 0, 1)


def test_the_lateness_threshold_leaves_the_pi_headroom():
    """The Pi's result.max_age_ms is 2000; the POST over HaLow has to fit in what is left."""
    assert MAX_FRAME_LATENESS_MS == 1500


def test_the_clock_offset_is_relearned_after_a_streak_of_late_frames(monkeypatch):
    """The offset is a running minimum, so a link that only gets slower would silence us.

    Every frame carries the same Pi stamp while this host's clock advances 2 s per frame, so
    each is later than the last. After MAX_LATE_STREAK skips the offset is re-learned from the
    next frame, which is on time again and is processed.
    """
    sense = make_sense(np.zeros((24, 32), dtype=np.float32))
    processed: list[str] = []
    monkeypatch.setattr(
        sense, "process", lambda frame_id, mono, jpeg: processed.append(frame_id) or {}
    )
    monkeypatch.setattr(sense, "post", lambda payload: 200)

    stamps = [("late", 5_000_000, b"")] * (MAX_LATE_STREAK + 2)
    monkeypatch.setattr(sense_module, "iter_frames", lambda *a, **k: iter(stamps))
    clock = iter(range(9_000_000, 9_000_000 + 4 * MAX_LATE_STREAK * 2_000, 2_000))
    monkeypatch.setitem(sense_module.__dict__, "monotonic_ms", lambda: next(clock))

    sense.stream_once()

    assert sense.skipped_late == MAX_LATE_STREAK
    assert processed == ["late", "late"]
    assert sense._late_streak == 0
    assert sense._clock_offset_ms is not None


def test_a_config_without_relay_urls_uses_the_relays_addresses(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("calibration_file: stereo_calibration.yaml\n")

    relay = ServiceConfig.load(path).relay

    assert relay.stream_url == "http://192.168.1.63:8090/stereo.mjpeg"
    assert relay.result_url == "http://192.168.1.63:8090/detections"
