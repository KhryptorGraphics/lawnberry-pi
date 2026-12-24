"""The detector loop's arithmetic: inference percentiles, the feed backoff, the status file."""

from __future__ import annotations

import io
import json

import pytest

from alta_npu import feed, stream
from alta_npu import service as service_module
from alta_npu.config import Config
from alta_npu.detector import Detection
from alta_npu.service import (
    FEED_BACKOFF_MAX_S,
    Service,
    backoff_s,
    describe,
    percentile,
    write_json,
)
from yard_perception.classes import COCO_NAMES, NAMES


def test_percentiles_are_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0
    assert percentile([30.4], 95) == 30.4
    assert percentile([], 50) is None


def test_the_feed_is_asked_once_a_frame_while_it_answers():
    assert backoff_s(0.2, 0) == 0.2


def test_a_silent_feed_is_asked_less_and_less_often_up_to_the_cap():
    waits = [backoff_s(0.2, n) for n in range(1, 8)]
    assert waits[:4] == pytest.approx([0.4, 0.8, 1.6, 3.2])
    assert waits[4:] == [FEED_BACKOFF_MAX_S] * 3 == [5.0] * 3


def test_detections_are_described_with_their_label():
    found = [Detection(0, 0.91234, (0.1, 0.2, 0.3, 0.4)), Detection(95, 0.5, (0, 0, 1, 1))]
    described = describe(found, ["person", "bicycle"])
    assert described[0] == {
        "class_id": 0,
        "label": "person",
        "score": 0.912,
        "box": [0.1, 0.2, 0.3, 0.4],
    }
    assert described[1]["label"] == "95"  # no label line for that id


def test_the_status_file_is_replaced_whole(tmp_path):
    path = tmp_path / "status.json"
    write_json(str(path), {"state": "running", "frames": 3})
    write_json(str(path), {"state": "stopped", "frames": 4})
    assert json.loads(path.read_text()) == {"frames": 4, "state": "stopped"}
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


def test_the_status_file_refuses_a_non_finite_number(tmp_path):
    with pytest.raises(ValueError):
        write_json(str(tmp_path / "status.json"), {"fps": float("nan")})
    assert list(tmp_path.iterdir()) == []  # no half-written file is left behind


class _Detector:
    npu, height, width, load_s, names_problem = True, 320, 320, 1.0, None

    def infer_image(self, image, *, min_score):
        return [Detection(2, 0.8, (0.1, 0.2, 0.3, 0.4))], 30.0


class _Sender:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def send(self, datagram: bytes) -> None:
        self.sent.append(datagram)


@pytest.mark.parametrize(
    "labels, code, listed",
    [
        (list(COCO_NAMES), stream.LIST_COCO, "coco"),
        (list(NAMES), stream.LIST_YARD, "yard"),
        (["car", "dog"], stream.LIST_OTHER, None),
        ([], stream.LIST_OTHER, None),  # no list that fits the model
    ],
)
def test_each_datagram_says_which_list_and_model_made_its_boxes(monkeypatch, labels, code, listed):
    image_module = pytest.importorskip("PIL.Image")
    key = bytes(range(32))
    service = Service(
        Config(), _Detector(), labels, key=key, key_problem=None, model_sha256="32c4" + "8" * 60
    )
    service.sender = _Sender()
    frame = io.BytesIO()
    image_module.new("RGB", (320, 320)).save(frame, format="JPEG")
    monkeypatch.setattr(
        service_module.feed, "fetch", lambda url, timeout: feed.Frame(frame.getvalue(), 7)
    )

    service.step()

    back = stream.unpack(service.sender.sent[0], key)
    assert (back.name_list, back.model_id) == (code, 0x32C4)
    status = service.status()
    assert (status["model_id"], status["class_list"], status["names_problem"]) == (
        "32c4",
        listed,
        None,
    )
