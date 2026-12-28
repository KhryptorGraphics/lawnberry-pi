"""Every part of the project that uses a graphics card, with its place on both GPU machines.

This list is owner ruling R38 in code: ``tests/unit/test_gpu_host.py`` fails when a program that
touches a card is missing here. ``docs/gpu-machines.md`` has the commands and the measurements.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class How:
    #: Room on the card it waits for, in MiB. 0: it runs on the processor here. None: it cannot run
    #: on this machine, and ``note`` says what to do instead.
    needs_mib: int | None
    note: str = ""


@dataclass(frozen=True, slots=True)
class Part:
    name: str
    what: str
    #: The set of ``python3 -m gpu_host install`` it runs in, or the script that installs it.
    environment: str
    #: The programs that touch the card, or start one that does.
    files: tuple[str, ...]
    thor: How
    v100: How

    def on(self, track: str) -> How:
        return {"thor": self.thor, "v100": self.v100}[track]


PARTS = (
    Part(
        name="live-detector",
        what="finds people, animals and things in the stereo picture while the mower works",
        environment="scripts/install_thor_stereo.sh",
        files=("thor/stereo_sense/detector.py",),
        thor=How(1_500),
        v100=How(1_500, "on the processors while others fill the card"),
    ),
    Part(
        name="detector-training",
        what="trains the yard detector",
        environment="training",
        files=(
            "workshop/train_detector.py",
            "workshop/export_detector.py",
            "workshop/ignore_bands.py",
        ),
        thor=How(30_000, "yolo26m, 640 px, batch 32"),
        v100=How(30_000, "yolo26m, 640 px, batch 32: the whole card, for days"),
    ),
    Part(
        name="ground-training",
        what="trains the model that tells kinds of ground apart",
        environment="training",
        files=("workshop/train_ground.py",),
        thor=How(12_000, "yolo26s-sem, 640 px, batch 16"),
        v100=How(12_000, "yolo26s-sem, 640 px, batch 16"),
    ),
    Part(
        name="cutline-training",
        what="trains the cut-line model for the Alta",
        environment="training",
        files=(
            "workshop/train_cutline.py",
            "workshop/cutline_model.py",
            "workshop/export_cutline.py",
        ),
        thor=How(4_000, "with --device cuda; the processor does it overnight"),
        v100=How(4_000, "with --device cuda"),
    ),
    Part(
        name="recording-labels",
        what="labels the mower's own recordings, with nobody looking",
        environment="training",
        files=("workshop/label_recordings.py", "workshop/labellers.py"),
        thor=How(11_000),
        v100=How(11_000),
    ),
    Part(
        name="labelling",
        what="proposes boxes for new photos",
        environment="training",
        files=("workshop/autolabel.py",),
        thor=How(11_000),
        v100=How(11_000),
    ),
    Part(
        name="scoring",
        what="scores a detector on labelled photos (the release gate)",
        environment="training",
        files=("scripts/eval_detector.py",),
        thor=How(0),
        v100=How(0),
    ),
    Part(
        name="synthetic-pictures",
        what="renders labelled pictures (Isaac Sim); the yard detector is not trained on them",
        environment="isaac",
        files=(
            "scripts/isaacsim-headless.sh",
            "scripts/isaacsim-rdp.sh",
            "workshop/isaac_sdg.py",
            "workshop/convert_assets.py",
            "workshop/newton_render_splat.py",
        ),
        thor=How(12_000, "about two minutes a picture"),
        v100=How(12_000, "about half a minute a picture"),
    ),
    Part(
        name="realistic-pictures",
        what="makes rendered pictures look like photos (Cosmos-Transfer2.5)",
        environment="workshop/cosmos_augment.py",
        files=("workshop/cosmos_augment.py",),
        thor=How(70_000),
        v100=How(None, "The model needs 65 GB and bf16: run it on the Thor and copy the pictures."),
    ),
    Part(
        name="hailo-conversion",
        what="converts a trained detector for the Pi's Hailo",
        environment="scripts/hailo_compile.sh",
        files=("scripts/hailo_compile.sh",),
        thor=How(None, "Hailo's compiler exists for x86-64 only: run it on the V100 server."),
        v100=How(0, "ruling R33"),
    ),
    Part(
        name="hailo-tuning",
        what="the same with extra training on the card (--gpu 0 --opt-level 2)",
        environment="scripts/hailo_compile.sh",
        files=("scripts/hailo_compile.sh",),
        thor=How(None, "Hailo's compiler exists for x86-64 only: run it on the V100 server."),
        v100=How(11_000, "no proven gain over the conversion on the processors"),
    ),
)


def part(name: str) -> Part:
    for candidate in PARTS:
        if candidate.name == name:
            return candidate
    raise KeyError(f"no part {name!r}: {', '.join(p.name for p in PARTS)}")
