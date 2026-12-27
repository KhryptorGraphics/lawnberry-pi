"""``scripts/eval_detector.py --backend har``: the DFC emulation path, with a faked DFC.

The real ``hailo_sdk_client`` only exists in the workshop DFC env. The fake records what the
backend feeds the runner and returns six raw YOLO26 head tensors containing one known detection,
so the letterbox input, the output pairing and the decode are checked end to end.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import json
import sys
import types
from contextlib import contextmanager

import numpy as np
import pytest

from scripts import eval_detector as ev
from workshop.classes import NAMES

SPEC = ev.DetectorSpec(
    arch="yolo26",
    input_size=640,
    class_names=tuple(NAMES),
    conf_threshold=0.25,
    max_det=100,
    tag="t",
)
HOSE = NAMES.index("hose")


def _heads(as_dict: bool, cells=((20, 10),)):
    """Six head tensors (NHWC): in photo i one 'hose' at stride-8 cell (gy, gx) = cells[i], with
    l,t,r,b = 2,3,4,5."""
    n, nc = len(cells), len(NAMES)
    out = {}
    for stride_cells in (80, 40, 20):
        out[f"box{stride_cells}"] = np.zeros((n, stride_cells, stride_cells, 4), np.float32)
        out[f"cls{stride_cells}"] = np.full((n, stride_cells, stride_cells, nc), -10.0, np.float32)
    for i, (gy, gx) in enumerate(cells):
        out["box80"][i, gy, gx] = (2.0, 3.0, 4.0, 5.0)
        out["cls80"][i, gy, gx, HOSE] = 5.0
    return out if as_dict else list(out.values())


def _fake_dfc(monkeypatch, heads, fed=None):
    """A stand-in ``hailo_sdk_client``; every array handed to ``infer`` is appended to ``fed``."""
    calls = []

    class InferenceContext(enum.Enum):
        SDK_QUANTIZED = "q"
        SDK_BIT_EXACT = "b"

    class ClientRunner:
        def __init__(self, har):
            calls.append(("har", har))

        @contextmanager
        def infer_context(self, ctx):
            calls.append(("context", ctx.name))
            yield "ctx-object"
            calls.append(("closed", None))

        def infer(self, ctx, data):
            calls.append(("infer", ctx, data.dtype, data.shape))
            if fed is not None:
                fed.append(data)
            return heads

    module = types.ModuleType("hailo_sdk_client")
    module.ClientRunner = ClientRunner
    module.InferenceContext = InferenceContext
    monkeypatch.setitem(sys.modules, "hailo_sdk_client", module)
    return calls


@pytest.mark.parametrize("as_dict", [False, True])
def test_har_backend_decodes_the_emulated_heads(monkeypatch, tmp_path, as_dict):
    calls = _fake_dfc(monkeypatch, _heads(as_dict))
    image = np.full((640, 640, 3), 7, dtype=np.uint8)  # 640x640: letterbox is the identity

    async def go():
        async with ev.HarBackend(tmp_path / "m.har", SPEC, "bit-exact") as be:
            return await be.predict(image)

    dets, ms = asyncio.run(go())

    assert calls[0] == ("har", str(tmp_path / "m.har"))
    assert calls[1] == ("context", "SDK_BIT_EXACT")
    assert calls[2] == ("infer", "ctx-object", np.dtype("float32"), (1, 640, 640, 3))
    assert calls[-1] == ("closed", None)  # the inference context is closed on exit
    assert len(dets) == 1 and dets[0]["class"] == "hose" and dets[0]["class_id"] == HOSE
    # x1,y1 = (cell centre - l,t) * 8; x2,y2 = (cell centre + r,b) * 8
    assert dets[0]["bbox"] == pytest.approx([68.0, 140.0, 116.0, 204.0])
    assert dets[0]["confidence"] == pytest.approx(1 / (1 + np.exp(-5.0)), rel=1e-5)
    assert ms >= 0


def test_all_photos_go_in_one_call_and_keep_their_own_boxes(monkeypatch, tmp_path):
    # The real ``infer`` prepares the emulated network for minutes on every call: one call a photo
    # would take days for the validation photos.
    cells = {"a": (20, 10), "b": (50, 60), "c": (5, 33)}
    calls = _fake_dfc(monkeypatch, _heads(False, cells.values()))
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for name, (gy, gx) in cells.items():
        (images / f"{name}.jpg").write_bytes(b"x")
        cx, cy = (gx + 0.5 + 1) * 8 / 640, (gy + 0.5 + 1) * 8 / 640  # l,t,r,b = 2,3,4,5 cells
        (labels / f"{name}.txt").write_text(f"{HOSE} {cx} {cy} {6 * 8 / 640} {8 * 8 / 640}\n")
    (tmp_path / "m.har").write_bytes(b"har")
    monkeypatch.setattr(ev, "_load_spec", lambda a: SPEC)
    monkeypatch.setattr(ev, "_read_rgb", lambda p: np.zeros((640, 640, 3), dtype=np.uint8))

    rc = ev.main(
        ["--backend", "har", "--model", str(tmp_path / "m.har"), "--spec", "s.json"]
        + ["--images", str(images), "--labels", str(labels), "--out", str(tmp_path / "r.json")]
    )

    assert rc == 0
    assert [c[3] for c in calls if c[0] == "infer"] == [(3, 640, 640, 3)]
    hose = json.loads((tmp_path / "r.json").read_text())["per_class"]["hose"]
    assert (hose["gt"], hose["tp"], hose["fp"], hose["fn"]) == (3, 3, 0, 0)


TWICE = dataclasses.replace(SPEC, middle_look=True)


def test_photos_that_are_looked_at_twice_keep_their_own_boxes_too(monkeypatch, tmp_path):
    pytest.importorskip("cv2")  # a photo to shrink
    # A large photo has two looks, a small one a single one: the second to go in is a middle.
    _fake_dfc(monkeypatch, _heads(False, [(50, 60), (5, 33), (20, 10)]))
    sizes = {"large": (960, 1280, 3), "small": (640, 640, 3)}
    monkeypatch.setattr(ev, "_read_rgb", lambda p: np.zeros(sizes[p.name], np.uint8))

    async def go():
        async with ev.HarBackend(tmp_path / "m.har", TWICE) as be:
            return [row async for row in be.predict_all([tmp_path / name for name in sizes])]

    (_, *large, two, _), (_, *small, one, _) = asyncio.run(go())

    assert (large, small) == ([960, 1280], [640, 640])
    assert [d["bbox"] for d in one] == [pytest.approx([68, 140, 116, 204])]
    middle, whole = sorted((d["bbox"] for d in two), key=lambda box: box[3])
    # cells (50, 60) at half size and 80 rows down, cells (5, 33) from column 320 and row 160 on
    assert whole == pytest.approx([936, 600, 1032, 728])
    assert middle == pytest.approx([572, 180, 620, 244])


@pytest.mark.parametrize("spec, seen", [(TWICE, (960, 1280)), (SPEC, (3000, 4000))])
def test_a_phones_photo_gets_the_size_of_the_mowers_picture(monkeypatch, tmp_path, spec, seen):
    """640 pixels of 4,000 are a far smaller part of a picture than 640 of the mower's 1,280."""
    pytest.importorskip("cv2")
    monkeypatch.setattr(ev, "_read_rgb", lambda p: np.zeros((3000, 4000, 3), np.uint8))
    _fake_dfc(monkeypatch, _heads(False, [(20, 10)] * (1 + spec.middle_look)))
    given = []

    class Chip(ev.HefBackend):
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def predict(self, rgb):
            given.append(rgb.shape[:2])
            return [], 0.0

    async def sizes(backend):
        async with backend as be:
            return [(h, w) async for _, h, w, *_ in be.predict_all([tmp_path / "p.jpg"])]

    assert asyncio.run(sizes(ev.HarBackend(tmp_path / "m.har", spec))) == [seen]
    assert asyncio.run(sizes(Chip("m.hef", spec))) == [seen] == given


def test_the_chip_gets_both_looks_in_one_call():
    pytest.importorskip("cv2")
    fed = []

    class Chip:
        async def infer(self, tensor):
            fed.append(tensor.shape)
            return types.SimpleNamespace(outputs=_heads(True, [(20, 10), (5, 33)]))

    backend = ev.HefBackend("m.hef", TWICE)
    backend.driver = Chip()

    dets, _ = asyncio.run(backend.predict(np.zeros((960, 1280, 3), np.uint8)))

    assert fed == [(2, 640, 640, 3)]
    boxes = sorted((d["bbox"] for d in dets), key=lambda box: box[0])
    assert boxes == [pytest.approx([136, 120, 232, 248]), pytest.approx([572, 180, 620, 244])]


def test_default_context_is_quantized(monkeypatch, tmp_path):
    calls = _fake_dfc(monkeypatch, _heads(False))

    async def go():
        async with ev.HarBackend(tmp_path / "m.har", SPEC):
            pass

    asyncio.run(go())

    assert ("context", "SDK_QUANTIZED") in calls


def test_har_backend_without_the_dfc_is_a_setup_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "hailo_sdk_client", None)  # import raises ImportError

    async def go():
        async with ev.HarBackend(tmp_path / "m.har", SPEC):
            pass

    with pytest.raises(ev.SetupError, match="hailo_sdk_client"):
        asyncio.run(go())


def test_har_backend_needs_an_explicit_spec(tmp_path, capsys):
    har = tmp_path / "m.har"
    har.write_bytes(b"har")

    rc = ev.main(["--backend", "har", "--model", str(har), "--predict", str(har)])

    assert rc == 2
    assert "--backend har needs --spec" in capsys.readouterr().err


def test_backend_factory_passes_the_context(tmp_path):
    har = tmp_path / "m.har"
    har.write_bytes(b"har")
    args = types.SimpleNamespace(backend="har", model=str(har), har_context="bit-exact")

    backend = ev._backend(args, SPEC)

    assert isinstance(backend, ev.HarBackend) and backend.context == "bit-exact"


def _gradient_image() -> np.ndarray:
    """640x640 RGB with a different value in every pixel/channel position (catches any reorder)."""
    return (np.arange(640 * 640 * 3) % 251).astype(np.uint8).reshape(640, 640, 3)


def test_har_backend_feeds_raw_0_to_255_pixels_in_nhwc(monkeypatch, tmp_path):
    # The runner gets the letterbox output as float32, NOT divided by 255: the zoo's model script
    # normalizes inside the network (the HEF's uint8 input path relies on the same layer), so a
    # /255 here would feed the emulated network a dark image and every recall would drop.
    # [UNVERIFIED against a real HAR: needs the DFC env; see the audit, TOOL-06.]
    fed: list[np.ndarray] = []
    _fake_dfc(monkeypatch, _heads(False), fed)
    image = _gradient_image()

    async def go():
        async with ev.HarBackend(tmp_path / "m.har", SPEC) as be:
            await be.predict(image)

    asyncio.run(go())

    [data] = fed
    assert data.dtype == np.float32 and data.shape == (1, 640, 640, 3)
    np.testing.assert_array_equal(data, image[np.newaxis].astype(np.float32))
    assert data.max() > 200  # i.e. still 0..255 pixels, not 0..1


def test_onnx_backend_feeds_nchw_pixels_scaled_to_0_1(monkeypatch, tmp_path):
    # The other side of "directly comparable": ONNX takes NCHW floats in 0..1 while the HAR and
    # the HEF take 0..255 NHWC. Pinned so a change to either side is deliberate.
    fed: dict[str, np.ndarray] = {}

    class Session:
        def __init__(self, path, providers):
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def run(self, outputs, feed):
            fed.update(feed)
            return [np.zeros((1, 3, 6), np.float32)]

    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    image = _gradient_image()

    async def go():
        async with ev.OnnxBackend(tmp_path / "m.onnx", SPEC) as be:
            return await be.predict(image)

    dets, _ = asyncio.run(go())

    x = fed["images"]
    assert dets == [] and x.dtype == np.float32 and x.shape == (1, 3, 640, 640)
    np.testing.assert_allclose(x, image.transpose(2, 0, 1)[np.newaxis] / 255.0, rtol=1e-6)


def test_the_onnx_looks_twice_one_picture_at_a_time(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    fed = []

    class Session:
        def __init__(self, path, providers):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def run(self, outputs, feed):
            fed.append(feed["images"].shape)
            # The same thing in both looks: at half its size, then as it is and a pixel smaller.
            box = [300, 300, 330, 320] if len(fed) == 1 else [281, 280, 339, 322]
            return [np.array([[[*box, 0.4 + len(fed) / 10, HOSE]]], np.float32)]

    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    async def go():
        async with ev.OnnxBackend(tmp_path / "m.onnx", TWICE) as be:
            return await be.predict(np.zeros((960, 1280, 3), np.uint8))

    [hose], _ = asyncio.run(go())

    assert fed == [(1, 3, 640, 640)] * 2
    assert hose["bbox"] == pytest.approx([600, 440, 660, 482])  # round both
    assert hose["confidence"] == pytest.approx(0.6)


def test_onnx_boxes_are_kept_at_the_limit_of_their_own_class(monkeypatch, tmp_path):
    class Session:
        def __init__(self, path, providers):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def run(self, outputs, feed):
            rows = [[10, 10, 50, 50, 0.3, HOSE], [60, 60, 90, 90, 0.3, 0]]
            return [np.array([rows], np.float32)]

    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    spec = dataclasses.replace(SPEC, conf_threshold=0.25, class_conf_thresholds={"hose": 0.5})

    async def go():
        async with ev.OnnxBackend(tmp_path / "m.onnx", spec) as be:
            return await be.predict(_gradient_image())

    dets, _ = asyncio.run(go())

    assert [d["class"] for d in dets] == [NAMES[0]]  # the hose is under its own limit


def test_onnx_output_with_a_class_id_the_spec_does_not_have_is_a_setup_error(monkeypatch, tmp_path):
    # A stale spec with fewer names than the model has classes: an IndexError traceback exits 1,
    # which a script reads as "the model failed the gate".
    class Session:
        def __init__(self, path, providers):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def run(self, outputs, feed):
            return [
                np.array([[[10, 10, 50, 50, 0.9, len(NAMES)]]], np.float32)
            ]  # one past the last class

    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    async def go():
        async with ev.OnnxBackend(tmp_path / "m.onnx", SPEC) as be:
            await be.predict(_gradient_image())

    with pytest.raises(
        ev.SetupError, match=f"class id {len(NAMES)} but the spec has {len(NAMES)} classes"
    ):
        asyncio.run(go())


def test_a_model_whose_heads_do_not_fit_the_spec_exits_2_not_1(monkeypatch, tmp_path, capsys):
    # decode_yolo26 raises ValueError for head tensors that cannot be paired with the class count.
    _fake_dfc(monkeypatch, _heads(False))
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    (labels / "a.txt").write_text("")
    (tmp_path / "m.har").write_bytes(b"har")
    short = dataclasses.replace(SPEC, class_names=tuple(NAMES[:10]))  # 10 names, 24-class heads
    monkeypatch.setattr(ev, "_load_spec", lambda a: short)
    monkeypatch.setattr(ev, "_read_rgb", lambda p: np.zeros((640, 640, 3), dtype=np.uint8))

    rc = ev.main(
        ["--backend", "har", "--model", str(tmp_path / "m.har"), "--spec", "s.json"]
        + ["--images", str(images), "--labels", str(labels), "--out", str(tmp_path / "r.json")]
    )

    assert rc == 2
    assert "the model output does not fit the spec" in capsys.readouterr().err
