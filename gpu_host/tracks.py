"""The two kinds of GPU machine a property can have, and which one this is.

Every part of the project that needs a GPU installs on both (owner ruling R38). What differs is
collected here, so no script asks for a card by its index or its marketing name: a machine is known
by its processor and by the card's compute capability, which decides which CUDA code runs at all.
``docs/gpu-machines.md`` has the parts, the limits and what was measured.
"""

from __future__ import annotations

import os
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .card import CardError, read_card


class NoTrack(RuntimeError):
    """This machine is neither of the two; the message says what it is instead."""


@dataclass(frozen=True, slots=True)
class Track:
    name: str
    title: str
    #: ``platform.machine()`` and the card's compute capability, the two marks of the machine.
    machine: str
    capability: str
    #: uv's name for the PyTorch builds that hold code for this card (``--torch-backend``).
    torch_backend: str
    #: Where environments and data go when ``LB`` is not set, under the home folder.
    envs: str
    data: str
    #: The socket on which a model switcher hands out the card; "" where nobody does.
    lease_socket: str

    def switcher(self) -> str:
        """``LB_GPU_LEASE`` names another socket than this track's, "" none."""
        return os.environ.get("LB_GPU_LEASE", self.lease_socket)

    def envs_dir(self) -> Path:
        return _root("envs", self.envs)

    def data_dir(self) -> Path:
        return _root("data", self.data)


TRACKS = {
    track.name: track
    for track in (
        Track(
            name="thor",
            title="NVIDIA Thor",
            machine="aarch64",
            capability="11.0",
            torch_backend="cu130",
            envs="thor-nvidia/envs",
            data="lawnberry-data",
            lease_socket="",
        ),
        Track(
            name="v100",
            title="Tesla V100 server",
            machine="x86_64",
            capability="7.0",
            # Builds for later CUDA versions hold no code for Volta; 2.14 is the last with this one.
            torch_backend="cu126",
            envs="nvme2/lawnberrypiserver/envs",
            data="nvme2/lawnberrypiserver/data",
            lease_socket="/run/strata-model-router/gpu.sock",
        ),
    )
}


def _root(kind: str, default: str) -> Path:
    """``$LB/<kind>`` when ``LB`` names a folder of its own, else ``default`` in the home folder."""
    chosen = os.environ.get("LB")
    return Path(chosen) / kind if chosen else Path.home() / default


def detect(machine: str | None = None, card: Callable = read_card) -> Track:
    """The track of this machine."""
    machine = machine or platform.machine()
    try:
        found = card()
    except CardError as exc:
        raise NoTrack(str(exc)) from exc
    for track in TRACKS.values():
        if (track.machine, track.capability) == (machine, found.capability):
            return track
    known = ", ".join(f"{t.title} ({t.machine}, {t.capability})" for t in TRACKS.values())
    raise NoTrack(
        f"{found.name} (compute capability {found.capability}) on {machine} is no GPU machine of "
        f"this project: {known}"
    )


def by_processor() -> Track | None:
    """The track with this processor, for whatever must not depend on whether the card answers: the
    V100 server's is sometimes lent to a virtual machine. None: neither machine's processor."""
    return next((t for t in TRACKS.values() if t.machine == platform.machine()), None)


def data_dir() -> Path:
    """The folder with ``datasets/``, ``sdg/`` and ``models/`` on whatever machine this is."""
    track = by_processor()
    return track.data_dir() if track else _root("data", "lawnberry-data")


def in_data(path: str) -> str:
    """``/data/...``, the data folder's name for programs in Isaac Sim, as this machine has it: a
    mount in the V100 server's container, ``LB_DATA`` on the Thor (``isaacsim-headless.sh``)."""
    root = os.environ.get("LB_DATA", "/data")
    return root + path.removeprefix("/data") if path.startswith("/data/") else path
