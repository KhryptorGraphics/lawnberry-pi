"""ONNX Runtime as far as the detector uses it, with or without a graphics card, the card's free
memory, and a model file with its sidecar."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gpu_host.card import CardError


@dataclass
class FakeCard:
    """What ONNX Runtime's CUDA provider does on this stand-in machine."""

    #: It quietly gives a processor session instead.
    falls_back: bool = False
    #: A session's runs after ``healthy_runs`` (the first is the warm-up) raise ``error``.
    error: str = ""
    healthy_runs: int = 0
    #: What the proof's convolution comes out as.
    convolution: float = 9.0
    sessions: list = field(default_factory=list)


class FreeMemory:
    """``read_card`` with ``free_mib`` free, and ``own_memory_free`` as ``own``: the same number
    on a card with memory of its own (the V100), None on one that shares the system's (the Thor).
    ``broken`` makes the question fail. Both count how often they are asked."""

    def __init__(self, free_mib: int, *, own_memory: bool = False) -> None:
        self.free_mib = free_mib
        self.own_memory = own_memory
        self.broken = ""
        self.asked = 0
        self.own_asked = 0

    def __call__(self) -> SimpleNamespace:
        self.asked += 1
        return SimpleNamespace(free_mib=self.free_mib)

    def own(self) -> int | None:
        self.own_asked += 1
        if self.broken:
            raise CardError(self.broken)
        return self.free_mib if self.own_memory else None


def onnxruntime(
    rows: list[list[float]],
    *,
    names: list[str] | None = None,
    output_shape: tuple = (1, 1000, 6),
    seen: list | None = None,
    card: FakeCard | None = None,
) -> SimpleNamespace:
    """A stand-in module whose sessions answer ``rows`` ``(N, 6)``; ``seen`` gets each input.
    ``sessions`` holds every session made, ``card`` says what the card's do."""
    card = card or FakeCard()
    sessions: list = []

    class SessionOptions:
        def __init__(self):
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None, enable_fallback=True):
            self.options, self.providers, self.enable_fallback = (
                sess_options,
                providers,
                enable_fallback,
            )
            self.on_card = isinstance(providers[0], tuple)
            self.runs = 0
            self.closed = False
            sessions.append(self)
            if self.on_card:
                card.sessions.append(self)

        def get_providers(self):
            if self.on_card and not card.falls_back:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)", shape=[1, 3, 640, 640])]

        def get_outputs(self):
            return [SimpleNamespace(name="output0", shape=list(output_shape))]

        def get_modelmeta(self):
            meta = {} if names is None else {"names": str(dict(enumerate(names)))}
            return SimpleNamespace(custom_metadata_map=meta)

        def run(self, outputs, feed):
            self.runs += 1
            if self.on_card and card.error and self.runs > card.healthy_runs:
                raise RuntimeError(card.error)
            if "x" in feed:  # the proof's convolution
                return [np.full((1, 1, 6, 6), card.convolution, dtype=np.float32)]
            if seen is not None:
                seen.append(feed["images"])
            return [np.array(rows, dtype=np.float32).reshape(-1, 6)[None]]

    return SimpleNamespace(
        SessionOptions=SessionOptions,
        InferenceSession=InferenceSession,
        preload_dlls=lambda: None,
        sessions=sessions,
    )


def card_sessions(ort: SimpleNamespace):
    """``CardSession`` without a process of its own: the same loading, in this one."""
    from thor.stereo_sense.detector import _open_on_card

    def open_card(model, *, gpu_mib, threads, only_card=False):
        session = _open_on_card(ort, model, gpu_mib, threads, only_card)
        return SimpleNamespace(
            run=lambda feed: session.run(None, feed),
            close=lambda: setattr(session, "closed", True),
        )

    return open_card


def card_runtime(
    rows: list[list[float]],
    *,
    falls_back: bool = False,
    error: str = "",
    healthy_runs: int = 0,
    pid_file: str | None = None,
    gate: str | None = None,
) -> SimpleNamespace:
    """The runtime for ``CardSession``'s own process (picklable with ``functools.partial``). It
    writes its process id to ``pid_file`` and loads only once the file ``gate`` exists, as a real
    load takes its time."""
    if pid_file:
        Path(pid_file).write_text(str(os.getpid()))
    while gate and not Path(gate).exists():
        time.sleep(0.01)
    card = FakeCard(falls_back=falls_back, error=error, healthy_runs=healthy_runs)
    return onnxruntime(rows, card=card)


def write_model(folder: Path, names: list[str], **sidecar) -> Path:
    """``yard.onnx`` (stand-in bytes) with ``yard.json``, the sidecar of those bytes."""
    model = folder / "yard.onnx"
    model.write_bytes(b"stand-in ONNX bytes")
    document = {
        "schema": "lawnberry-detector/1",
        "arch": "yolo26",
        "input_size": 640,
        "class_names": names,
        "onnx_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        **sidecar,
    }
    (folder / "yard.json").write_text(json.dumps(document), encoding="utf-8")
    return model
