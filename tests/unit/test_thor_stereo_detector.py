"""The GPU machine's semantic detector: an ONNX export with its sidecar, and where it runs - on the
card or on the processors. The card, ONNX Runtime and its process are stand-ins."""

from __future__ import annotations

import functools
import json
import logging
import os
import signal
import sys
from types import SimpleNamespace

import pytest

from gpu_host.card import CardError
from tests.unit._onnx_fake import (
    FakeCard,
    FreeMemory,
    card_runtime,
    card_sessions,
    onnxruntime,
    write_model,
)
from thor.stereo_sense import detector as thor_detector
from thor.stereo_sense.config import SemanticSettings
from yard_perception.classes import NAMES

np = pytest.importorskip("numpy")

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
GRID = np.full((24, 32), 2000, dtype=np.uint16)
#: One person, in the letterboxed input's pixels.
ROWS = [[64, 128, 128, 176, 0.9, 0]]


@pytest.fixture(autouse=True)
def no_real_card(monkeypatch):
    """A test that does not name a card must not reach for this machine's."""
    monkeypatch.setattr(thor_detector, "read_card", FreeMemory(0))
    monkeypatch.setattr(thor_detector, "own_memory_free", FreeMemory(0).own)


# -- the ONNX export with its sidecar ----------------------------------------------------------


def _onnx(monkeypatch, tmp_path, rows, *, names=None, seen=None, **sidecar):
    pytest.importorskip("cv2")  # the letterbox is OpenCV's; CI installs none
    names = list(names or NAMES)
    fake = onnxruntime(rows, names=names, seen=seen)
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: fake)
    return thor_detector.OnnxDetector(write_model(tmp_path, names, **sidecar), device="cpu")


def test_onnx_boxes_come_back_through_the_letterbox_to_the_raw_picture(monkeypatch, tmp_path):
    # A 640x480 picture sits under an 80 px bar in the square input.
    detector = _onnx(monkeypatch, tmp_path, [[64, 80 + 48, 128, 80 + 96, 0.9, 0]])

    (found,) = detector.detect(FRAME, GRID)

    assert found["label"] == "person" and found["score"] == 0.9
    assert found["bbox"] == [0.1, 0.1, 0.2, 0.2]
    assert found["distance_m"] == 2.0


def test_the_picture_goes_in_as_rgb_between_the_trainings_grey_bars(monkeypatch, tmp_path):
    seen: list = []
    blue = np.zeros((480, 640, 3), dtype=np.uint8)
    blue[..., 0] = 255  # BGR

    _onnx(monkeypatch, tmp_path, [], seen=seen).boxes(blue)

    (tensor,) = seen
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor[0, :, 0, 0] == pytest.approx([114 / 255] * 3)
    assert tensor[0, :, 320, 320].tolist() == [0.0, 0.0, 1.0]  # RGB


def test_the_sidecars_class_limits_and_offset_decide_what_is_reported(monkeypatch, tmp_path):
    rows = [
        [100, 100, 140, 140, 0.30, 0],  # person 0.54 after the offset: over 0.5
        [200, 100, 240, 140, 0.20, 0],  # person 0.40: under
        [300, 100, 340, 140, 0.10, 1],  # pet 0.23: over its own 0.2
        [400, 100, 440, 140, 0.05, 1],  # pet 0.13: under
    ]
    detector = _onnx(
        monkeypatch,
        tmp_path,
        rows,
        schema="lawnberry-detector/3",
        conf_threshold=0.5,
        class_conf_thresholds={"pet": 0.2},
        logit_offset=1.0,
    )

    found = detector.detect(FRAME, GRID)

    assert [(f["label"], f["score"]) for f in found] == [("person", 0.538), ("pet", 0.232)]


def test_rows_the_pi_would_refuse_the_result_for_are_not_reported(monkeypatch, tmp_path):
    rows = [
        [float("nan"), 100, 140, 140, 0.9, 0],
        [100, 10, 140, 60, 0.9, 0],  # wholly in the top bar: empty in the picture
        [140, 100, 100, 140, 0.9, 0],  # reversed
        [100, 100, 140, 140, 0.9, 99],  # no such class
        [100, 100, 140, 140, 0.8, 0],
    ]

    found = _onnx(monkeypatch, tmp_path, rows).detect(FRAME, GRID)

    assert [f["score"] for f in found] == [0.8]


def test_a_sidecar_of_another_file_is_refused_by_name(monkeypatch, tmp_path):
    model = write_model(tmp_path, list(NAMES))
    model.write_bytes(b"another export")

    with pytest.raises(thor_detector.ModelError, match="not the sidecar of yard.onnx"):
        thor_detector.OnnxDetector(model)


def test_a_hefs_sidecar_is_not_taken_for_the_onnx(monkeypatch, tmp_path):
    model = write_model(tmp_path, list(NAMES), hef_sha256="ab" * 32)
    sidecar = tmp_path / "yard.json"
    document = json.loads(sidecar.read_text())
    del document["onnx_sha256"]
    sidecar.write_text(json.dumps(document))

    with pytest.raises(thor_detector.ModelError, match="HEF's sidecar"):
        thor_detector.OnnxDetector(model)


def test_a_model_and_a_sidecar_that_disagree_on_a_name_are_refused(monkeypatch, tmp_path):
    own = list(NAMES)
    own[2] = "car"
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: onnxruntime([], names=own))

    with pytest.raises(thor_detector.ModelError, match="class 2 is 'car' in yard.onnx"):
        thor_detector.OnnxDetector(write_model(tmp_path, list(NAMES)))


def test_a_missing_model_and_an_unknown_kind_are_named(tmp_path):
    with pytest.raises(thor_detector.ModelError, match="nope.onnx does not exist"):
        thor_detector.OnnxDetector(tmp_path / "nope.onnx")
    with pytest.raises(thor_detector.ModelError, match="best.pt is not an .onnx model"):
        thor_detector.OnnxDetector(tmp_path / "best.pt")


@pytest.mark.parametrize(
    ("names", "opset", "why"),
    [
        (["person", "car"], 17, "class 1 is 'car' in the model and 'pet'"),
        (list(NAMES), 20, "opset 20, not the 17"),
    ],
)
def test_the_installers_check_names_what_does_not_match(monkeypatch, tmp_path, names, opset, why):
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: onnxruntime([], names=names))
    fake_onnx = SimpleNamespace(
        load=lambda path, load_external_data: SimpleNamespace(
            opset_import=[SimpleNamespace(domain="", version=opset)]
        )
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    model = write_model(tmp_path, names)

    with pytest.raises(thor_detector.ModelError, match=why):
        thor_detector.check_model(model, tmp_path / "yard.json")


def test_the_installers_check_takes_the_repositorys_export(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    monkeypatch.setattr(
        thor_detector, "load_onnxruntime", lambda: onnxruntime([], names=list(NAMES[:60]))
    )
    opsets = [SimpleNamespace(domain="ai.onnx", version=17)]
    fake_onnx = SimpleNamespace(
        load=lambda p, load_external_data: SimpleNamespace(opset_import=opsets)
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    model = write_model(tmp_path, list(NAMES[:60]))

    assert thor_detector.check_model(model, tmp_path / "yard.json").startswith(
        "60 yard classes, opset 17"
    )


# -- where it runs: the card or the processors -------------------------------------------------


def _placed(
    monkeypatch,
    tmp_path,
    *,
    free_mib=30_000,
    device="auto",
    now=(0.0,),
    own_memory=False,
    **card,
):
    """A detector whose card has ``free_mib`` free, its own memory or the system's (the Thor);
    ``now[0]`` is its clock."""
    pytest.importorskip("cv2")
    fake = FakeCard(**card)
    ort = onnxruntime(ROWS, names=list(NAMES), card=fake)
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: ort)
    memory = FreeMemory(free_mib, own_memory=own_memory)
    detector = thor_detector.OnnxDetector(
        write_model(tmp_path, list(NAMES)),
        device=device,
        card=memory,
        card_session=card_sessions(ort),
        own_free=memory.own,
        clock=lambda: now[0],
    )
    return SimpleNamespace(detector=detector, card=fake, memory=memory, ort=ort)


def _processor_runs(placed):
    return sum(session.runs for session in placed.ort.sessions if not session.on_card)


def test_it_runs_on_the_card_when_there_is_room(monkeypatch, tmp_path):
    placed = _placed(monkeypatch, tmp_path)

    assert placed.detector.boxes(FRAME)

    assert placed.detector.on_card and placed.detector.note is None
    (session,) = placed.card.sessions
    assert session.runs == 2  # the warm-up, then the picture
    limits = {
        "device_id": 0,
        "gpu_mem_limit": 1500 * 1024 * 1024,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_use_max_workspace": "0",
    }
    assert session.providers == [("CUDAExecutionProvider", limits)]
    assert _processor_runs(placed) == 0


def test_without_room_it_runs_on_the_processors_and_says_why(monkeypatch, tmp_path):
    placed = _placed(monkeypatch, tmp_path, free_mib=552)

    assert placed.detector.boxes(FRAME)

    assert placed.detector.note == "on the processor: 552 MiB of the card are free, 1500 needed"
    assert placed.card.sessions == []


def test_a_full_card_leaves_the_same_picture_to_the_processors(monkeypatch, tmp_path, caplog):
    placed = _placed(monkeypatch, tmp_path)
    placed.detector.boxes(FRAME)
    placed.card.error = (
        "[ONNXRuntimeError] : 1 : FAIL : /onnxruntime_src/core/framework/bfc_arena.cc:376 "
        "Failed to allocate memory for requested buffer of size 1638400"
    )
    caplog.clear()

    with caplog.at_level(logging.INFO, logger=thor_detector.__name__):
        assert placed.detector.boxes(FRAME)

    assert placed.detector.note == "on the processor: the card is out of memory"
    assert placed.card.sessions[0].closed and not placed.detector.on_card
    (line,) = caplog.messages
    assert "bfc_arena" in line and "ms a picture" in line
    placed.detector.boxes(FRAME)
    assert len(placed.card.sessions) == 1 and placed.memory.asked == 1  # no new try yet


def test_it_goes_back_to_the_card_a_minute_later_once_there_is_room(monkeypatch, tmp_path):
    now = [0.0]
    placed = _placed(monkeypatch, tmp_path, free_mib=552, now=now)
    placed.detector.boxes(FRAME)
    now[0] = 60.0
    placed.detector.boxes(FRAME)  # still full
    placed.memory.free_mib = 30_000
    now[0] = 119.0
    placed.detector.boxes(FRAME)
    assert placed.memory.asked == 2 and placed.card.sessions == []

    now[0] = 120.0
    placed.detector.boxes(FRAME)

    assert placed.detector.on_card and placed.detector.note is None


def test_a_released_card_is_taken_again_by_the_next_picture(monkeypatch, tmp_path):
    placed = _placed(monkeypatch, tmp_path)
    placed.detector.boxes(FRAME)

    placed.detector.release()
    assert not placed.detector.on_card and placed.card.sessions[0].closed
    placed.detector.boxes(FRAME)

    assert placed.detector.on_card
    assert [session.closed for session in placed.card.sessions] == [True, False]


@pytest.mark.parametrize(
    ("card", "why"),
    [
        ({"falls_back": True}, "ONNX Runtime did not take the card"),
        # A cuDNN without code for this card fails at the warm-up, not when the session opens.
        ({"error": "CUDNN_STATUS_NOT_SUPPORTED"}, "CUDNN_STATUS_NOT_SUPPORTED"),
    ],
)
def test_a_card_that_cannot_run_the_model_is_not_used(monkeypatch, tmp_path, card, why):
    placed = _placed(monkeypatch, tmp_path, **card)

    assert placed.detector.boxes(FRAME)

    assert not placed.detector.on_card
    assert why in placed.detector.note and placed.detector.note.startswith("on the processor:")


@pytest.mark.parametrize(
    ("free_mib", "error", "why"),
    [
        (552, "", "no card: 552 MiB of the card are free, 1500 needed"),
        (30_000, "CUDA error: out of memory", "no card: the card is out of memory"),
    ],
)
def test_gpu_only_without_the_card_is_down_and_never_on_the_processors(
    monkeypatch, tmp_path, free_mib, error, why
):
    # One healthy run: the warm-up of the second case.
    placed = _placed(
        monkeypatch, tmp_path, free_mib=free_mib, device="gpu", error=error, healthy_runs=1
    )

    with pytest.raises(CardError, match=why):
        placed.detector.boxes(FRAME)

    assert _processor_runs(placed) == 0 and not placed.detector.on_card


def test_cpu_never_asks_for_the_card(monkeypatch, tmp_path):
    placed = _placed(monkeypatch, tmp_path, device="cpu")

    assert placed.detector.boxes(FRAME)

    assert placed.memory.asked == 0 and placed.card.sessions == []
    assert placed.memory.own_asked == 0 and placed.detector.note is None


def test_a_card_that_shares_the_systems_memory_is_not_watched(monkeypatch, tmp_path):
    placed = _placed(monkeypatch, tmp_path)
    for _ in range(3):
        placed.detector.boxes(FRAME)
    placed.detector.release()
    placed.detector.boxes(FRAME)

    assert placed.detector.on_card and placed.memory.own_asked == 1


# -- a card with memory of its own (the V100), shared with programs that size themselves by it ---


def _on_the_v100(monkeypatch, tmp_path, now, **kwargs):
    """A detector that has taken a V100's card: on the processors until two looks a minute apart
    found the same room."""
    placed = _placed(monkeypatch, tmp_path, own_memory=True, now=now, **kwargs)
    placed.detector.boxes(FRAME)
    assert not placed.detector.on_card and "nobody is loading" in placed.detector.note
    now[0] = 60.0
    placed.detector.boxes(FRAME)
    assert placed.detector.on_card and placed.detector.note is None
    return placed


def test_looks_far_apart_do_not_show_that_nobody_is_loading(monkeypatch, tmp_path):
    now = [0.0]
    placed = _placed(monkeypatch, tmp_path, own_memory=True, now=now)
    placed.detector.boxes(FRAME)
    now[0] = 3600.0  # no pictures for an hour
    placed.detector.boxes(FRAME)
    assert not placed.detector.on_card

    now[0] = 3660.0
    placed.detector.boxes(FRAME)

    assert placed.detector.on_card


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"free_mib": 22_000}, "somebody else needs the card"),  # a model loads
        # The question itself fails: leave too, and do not take the card for the Thor's.
        ({"broken": "nvidia-smi does not answer"}, "nvidia-smi does not answer"),
        ({"own_memory": False}, "nvidia-smi does not say how much of the card is free"),
    ],
)
def test_somebody_taking_memory_sends_the_detector_off_the_card(
    monkeypatch, tmp_path, caplog, change, why
):
    placed = _on_the_v100(monkeypatch, tmp_path, [0.0])
    vars(placed.memory).update(change)
    processor_runs = _processor_runs(placed)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger=thor_detector.__name__):
        assert placed.detector.boxes(FRAME)  # the picture on the card still counts
        assert not placed.detector.on_card and placed.card.sessions[-1].closed
        assert _processor_runs(placed) == processor_runs
        assert placed.detector.boxes(FRAME)

    assert _processor_runs(placed) == processor_runs + 1
    assert placed.detector.note == f"on the processor: {why}"
    # A move, not an error.
    assert [record.levelno for record in caplog.records] == [logging.INFO]


def test_it_comes_back_only_once_the_cards_memory_stays(monkeypatch, tmp_path):
    now = [0.0]
    placed = _on_the_v100(monkeypatch, tmp_path, now)
    placed.memory.free_mib = 20_000
    placed.detector.boxes(FRAME)  # leaves at 60 s
    # Loading goes on: no room, then room again but still moving.
    for now[0], placed.memory.free_mib in [(120.0, 1_000), (180.0, 5_000), (240.0, 9_000)]:
        placed.detector.boxes(FRAME)
        assert not placed.detector.on_card

    now[0], placed.memory.free_mib = 300.0, 9_150  # a card's memory wobbles a little
    placed.detector.boxes(FRAME)

    assert placed.detector.on_card and placed.detector.note is None


def test_after_an_error_of_the_card_two_looks_are_needed_again(monkeypatch, tmp_path):
    now = [0.0]
    placed = _on_the_v100(monkeypatch, tmp_path, now)
    placed.card.error = "CUDA error: out of memory"
    placed.detector.boxes(FRAME)
    placed.card.error = ""

    now[0] = 120.0
    placed.detector.boxes(FRAME)
    assert not placed.detector.on_card
    now[0] = 180.0
    placed.detector.boxes(FRAME)

    assert placed.detector.on_card


def test_memory_freed_on_the_card_keeps_the_detector_there(monkeypatch, tmp_path):
    placed = _on_the_v100(monkeypatch, tmp_path, [0.0])
    placed.memory.free_mib = 40_000
    placed.detector.boxes(FRAME)
    placed.memory.free_mib = 39_850
    placed.detector.boxes(FRAME)
    assert placed.detector.on_card

    placed.memory.free_mib = 39_700  # 300 less than the most it saw: somebody took some
    placed.detector.boxes(FRAME)

    assert not placed.detector.on_card


# -- the installer's trial ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("free_mib", "own_memory", "convolution", "expected"),
    [
        (30_000, False, 9.0, "on the card; a convolution on the card came out right"),
        # The V100: at once, although the service would wait a minute.
        (30_000, True, 9.0, "on the card; a convolution on the card came out right"),
        (30_000, False, 4.0, "on the card; the card is not proven: the card computes a conv"),
        (552, False, 9.0, "needed; the card had no room to prove it"),
    ],
)
def test_the_installers_trial_proves_the_card_and_says_where_it_runs(
    monkeypatch, tmp_path, free_mib, own_memory, convolution, expected
):
    pytest.importorskip("cv2")
    fake = FakeCard(convolution=convolution)
    ort = onnxruntime(ROWS, names=list(NAMES), card=fake)
    monkeypatch.setattr(thor_detector, "load_onnxruntime", lambda: ort)
    monkeypatch.setattr(thor_detector, "_convolution", lambda: b"one convolution")
    memory = FreeMemory(free_mib, own_memory=own_memory)

    report = thor_detector.trial_run(
        SemanticSettings(model_path=str(write_model(tmp_path, list(NAMES)))),
        card=memory,
        card_session=card_sessions(ort),
        own_free=memory.own,
    )

    assert "ms a picture" in report and expected in report
    # Nothing of the trial stays on the card; the proof ran with no way back to the processor.
    assert all(session.closed for session in fake.sessions)
    proofs = [s.options.entries.get("session.disable_cpu_ep_fallback") for s in fake.sessions]
    assert proofs == ([] if free_mib < 1500 else ["1", None])


# -- the card's session in a process of its own -------------------------------------------------

IMAGES = {"images": np.zeros((1, 3, 640, 640), dtype=np.float32)}


def _card_process(tmp_path, **card):
    pid_file = tmp_path / "pid"
    runtime = functools.partial(card_runtime, ROWS, pid_file=str(pid_file), **card)
    session = thor_detector.CardSession("model.onnx", gpu_mib=1500, threads=1, runtime=runtime)
    return session, int(pid_file.read_text())


def test_the_cards_session_runs_in_another_process_that_ends_on_close(tmp_path):
    session, pid = _card_process(tmp_path)

    (rows,) = session.run(IMAGES)
    session.close()

    assert pid != os.getpid() and rows.shape == (1, 1, 6)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_the_cards_process_passes_on_why_a_picture_failed(tmp_path):
    session, _ = _card_process(tmp_path, error="Failed to allocate memory", healthy_runs=1)

    with pytest.raises(CardError, match="Failed to allocate memory"):
        session.run(IMAGES)
    session.close()


def test_a_cards_process_that_dies_is_a_card_error(tmp_path):
    session, pid = _card_process(tmp_path)
    os.kill(pid, signal.SIGKILL)

    with pytest.raises(CardError, match="card's process"):
        session.run(IMAGES)
    session.close()


def test_a_card_process_that_cannot_take_the_card_is_refused(tmp_path):
    with pytest.raises(CardError, match="did not take the card"):
        _card_process(tmp_path, falls_back=True)


# -- ranging a raw box in the rectified grid ---------------------------------------------------


def test_a_raw_box_is_ranged_where_the_rectified_picture_shows_it():
    grid = np.full((24, 32), 1000, dtype=np.uint16)
    grid[:, 16:] = 3000
    box = (0.1, 0.1, 0.5, 0.3)  # ymin, xmin, ymax, xmax: in the left half

    assert thor_detector.range_for_box(box, grid) == 1.0
    assert thor_detector.range_for_box(box, grid, lambda x, y: (x + 0.5, y)) == 3.0
    # Moved off the picture the grid is of: no range, never a border cell's.
    assert thor_detector.range_for_box(box, grid, lambda x, y: (x + 2.0, y)) is None
