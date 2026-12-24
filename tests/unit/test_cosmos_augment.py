"""``workshop/cosmos_augment.py``: only pictures whose geometry stayed, and honest when it cannot.

The label file is copied byte for byte, so the test that matters is that a picture with anything
moved or gone never reaches ``images/``. The model is a stand-in process with the command line
of NVIDIA's ``examples/inference.py``; everything around it is the real program.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from workshop import cosmos_augment as ca

REPO = Path(__file__).resolve().parents[2]
SIZE = (320, 240)
#: (x0, y0, x1, y1) of the three objects of a scene, in pixels.
OBJECTS = ((30, 120, 90, 190), (140, 60, 190, 140), (230, 150, 290, 200))


def scene(seed: int = 0, objects: tuple = OBJECTS) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 3, (SIZE[1], SIZE[0], 3))
    canvas = Image.fromarray(np.clip(np.array([90, 130, 70]) + noise, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    for index, (x0, y0, x1, y1) in enumerate(objects):
        colour = ((200, 60, 50), (60, 60, 190), (220, 210, 80))[index % 3]
        draw.rectangle((x0, y0, x1, y1), fill=colour)
        draw.ellipse((x0 + 10, y0 + 10, x1 - 10, y1 - 10), fill=(40, 40, 40))
    return np.asarray(canvas)


def labels(objects: tuple = OBJECTS) -> str:
    w, h = SIZE
    return "".join(
        f"{i} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} "
        f"{(y1 - y0) / h:.6f}\n"
        for i, (x0, y0, x1, y1) in enumerate(objects)
    )


def boxes(objects: tuple = OBJECTS) -> list[ca.Box]:
    return [(i, *map(float, box)) for i, box in enumerate(objects)]


def repaint(a: np.ndarray) -> np.ndarray:
    """Another look, same geometry: other colours, light falling off, grain."""
    x = (a[..., [2, 0, 1]].astype(float) / 255) ** 0.8
    x *= np.linspace(0.7, 1.15, a.shape[1])[None, :, None]
    x += np.random.default_rng(5).normal(0, 0.04, a.shape[:2])[..., None]
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------------------------ the check
def moved_object(a: np.ndarray) -> np.ndarray:
    """Object 1 is 14 px further right; everything else is where it was."""
    x0, y0, x1, y1 = OBJECTS[1]
    out = a.copy()
    out[y0 : y1 + 1, x0 : x1 + 1] = a[10 : 11 + y1 - y0, 240 : 241 + x1 - x0]  # plain ground
    out[y0 : y1 + 1, x0 + 14 : x1 + 15] = a[y0 : y1 + 1, x0 : x1 + 1]
    return repaint(out)


@pytest.mark.parametrize(
    ("change", "verdict"),
    [
        (lambda a: a, None),
        (repaint, None),
        (lambda a: np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(1.5))), None),
        (lambda a: np.roll(repaint(a), 1, axis=1), None),
        (lambda a: np.roll(repaint(a), 6, axis=1), "the picture moved 6 px"),
        (lambda a: moved_object(a), "box 1 (class 1) moved"),
        (lambda a: repaint(scene(objects=(OBJECTS[0], OBJECTS[2]))), "box 1 (class 1)"),
        (lambda a: a[:200], "size 320x200 differs"),
    ],
    ids=["same", "repainted", "blurred", "1px", "shifted", "object-moved", "removed", "size"],
)
def test_a_picture_is_kept_only_when_its_geometry_stayed(change, verdict):
    source = scene()
    reason, _ = ca.check_picture(source, change(source), boxes())
    if verdict is None:
        assert reason is None
    else:
        assert reason is not None and verdict in reason


def test_a_box_without_contour_cannot_be_checked():
    flat = (0, 120.0, 10.0, 160.0, 40.0)  # plain background
    assert ca.uncheckable(scene(), boxes()) is None
    assert "box 3 (class 0)" in ca.uncheckable(scene(), [*boxes(), flat])


# ------------------------------------------------------------------------------ the program
STAND_IN = """#!{python}
import json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

args = sys.argv[1:]
spec = Path(args[args.index("-i") + 1])
out = Path(args[args.index("-o") + 1])
plan = json.loads(Path("plan.json").read_text())
Path("pid").write_text(str(os.getpid()))
samples = [json.loads(line) for line in spec.read_text().splitlines()]
with open("calls.log", "a") as calls:
    calls.write(" ".join(Path(s["video_path"]).stem for s in samples) + "\\n")
for number, sample in enumerate(samples, 1):
    how = plan.get(Path(sample["video_path"]).stem, "repaint")
    print(f"[{{number}}/{{len(samples)}}] Processing sample {{sample['name']}}", flush=True)
    if how == "crash":
        print("RuntimeError: CUDA error", flush=True)
        sys.exit(3)
    if how == "refuse":
        print("GUARDRAIL BLOCKED: Qwen3Guard", flush=True)
    if how == "hang":
        time.sleep(600)
    if how in ("refuse", "silent"):
        continue
    a = np.asarray(Image.open(sample["video_path"]).convert("RGB"))
    a = np.roll(a, 12, axis=1) if how == "move" else a[..., [2, 0, 1]]
    Image.fromarray(a).save(out / f"{{sample['name']}}.jpg", quality=95)
    (out / f"{{sample['name']}}.txt").write_text(sample["prompt"])
"""


class Bench:
    """A source set, the restored software as the program expects it, and a stand-in model."""

    def __init__(self, root: Path, names: tuple[str, ...] = ("a", "b", "c")) -> None:
        self.source = root / "set"
        self.out = root / "out"
        self.target = self.out / "set"
        self.env = root / "env"
        self.checkout = root / "checkout"
        self.models = root / "hub"
        (self.source / "images").mkdir(parents=True)
        (self.source / "labels").mkdir()
        for seed, name in enumerate(names):
            Image.fromarray(scene(seed)).save(self.source / "images" / f"{name}.jpg", quality=95)
            (self.source / "labels" / f"{name}.txt").write_text(labels())
        (self.env / "bin").mkdir(parents=True)
        for tool, text in (("python", STAND_IN.format(python=sys.executable)), ("uvx", "")):
            (self.env / "bin" / tool).write_text(text)
            (self.env / "bin" / tool).chmod(0o755)
        (self.checkout / "examples").mkdir(parents=True)
        (self.checkout / "examples" / "inference.py").write_text("")
        for _, repo, revision, name in ca.CHECKPOINTS:
            folder = self.models / f"models--{repo.replace('/', '--')}"
            if revision is None:
                (folder / "refs").mkdir(parents=True)
                (folder / "refs" / "main").write_text("abc")
            weights = folder / "snapshots" / (revision or "abc") / (name or "model.safetensors")
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"w")
        self.plan({})

    def plan(self, plan: dict[str, str]) -> None:
        (self.checkout / "plan.json").write_text(json.dumps(plan))

    def argv(self, *extra: str) -> list[str]:
        return [
            *("--sdg", str(self.source), "--out", str(self.out), "--env", str(self.env)),
            *("--checkout", str(self.checkout), "--models", str(self.models), *extra),
        ]

    def run(self, *extra: str) -> int:
        return ca.main(self.argv(*extra))

    def calls(self) -> list[str]:
        log = self.checkout / "calls.log"
        return log.read_text().splitlines() if log.exists() else []

    def manifest(self) -> dict:
        return json.loads((self.target / "manifest.json").read_text())["frames"]

    def kept(self) -> list[str]:
        return sorted(p.name for p in (self.target / "images").glob("*"))


@pytest.fixture
def machine(monkeypatch):
    """A machine that is free: no training, memory to spare, the GPU not hidden."""
    monkeypatch.setattr(ca, "training_running", lambda: False)
    monkeypatch.setattr(ca, "free_gb", lambda: 100.0)
    monkeypatch.setattr(ca, "POLL_SECONDS", 0.05)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_kept_pictures_get_their_labels_and_moved_ones_are_listed(tmp_path, machine, capsys):
    bench = Bench(tmp_path)
    bench.plan({"b": "move"})

    assert bench.run("--prompt", "a yard") == 0

    assert bench.kept() == ["a.jpg", "c.jpg"]
    assert sorted(p.name for p in (bench.target / "labels").iterdir()) == ["a.txt", "c.txt"]
    assert (bench.target / "labels" / "a.txt").read_bytes() == labels().encode()
    assert (bench.target / "rejected" / "b.jpg").is_file()
    entries = bench.manifest()
    assert entries["b.jpg"]["verdict"] == "rejected" and "moved" in entries["b.jpg"]["reason"]
    assert entries["a.jpg"]["verdict"] == "kept" and entries["a.jpg"]["prompt"] == "a yard"
    assert entries["a.jpg"]["revision"] == ca.REVISION
    assert entries["a.jpg"]["seed"] != entries["c.jpg"]["seed"]
    assert "rejected set/b.jpg" in capsys.readouterr().out
    assert len(bench.calls()) == 1, "the model is loaded once for all frames"


def test_a_second_run_renders_only_what_changed(tmp_path, machine):
    bench = Bench(tmp_path)
    bench.plan({"b": "move"})
    assert bench.run("--limit", "2") == 0
    assert bench.calls() == ["a b"]

    assert bench.run() == 0
    assert bench.run() == 0
    assert bench.calls() == ["a b", "c"]  # judged frames, kept or rejected, are done

    Image.fromarray(scene(7)).save(bench.source / "images" / "a.jpg", quality=95)
    (bench.target / "images" / "c.jpg").unlink()
    assert bench.run() == 0
    assert bench.calls()[-1] == "a c"
    assert bench.run("--seed", "9") == 0
    assert bench.calls()[-1] == "a b c"


def test_a_crash_is_an_error_and_keeps_what_was_finished(tmp_path, machine, capsys):
    bench = Bench(tmp_path)
    bench.plan({"b": "crash"})

    assert bench.run() == 1
    assert "CUDA error" in capsys.readouterr().err
    assert bench.kept() == ["a.jpg"] and list(bench.manifest()) == ["a.jpg"]

    bench.plan({})
    assert bench.run() == 0
    assert bench.calls()[-1] == "b c"
    assert bench.kept() == ["a.jpg", "b.jpg", "c.jpg"]


def test_a_guardrail_refusal_is_a_rejection_and_silence_is_an_error(tmp_path, machine):
    bench = Bench(tmp_path)
    bench.plan({"b": "refuse"})
    assert bench.run() == 0
    assert "guardrail" in bench.manifest()["b.jpg"]["reason"]

    bench.plan({"b": "silent"})
    assert bench.run("--seed", "2") == 1
    bench.plan({})
    assert bench.run("--seed", "2") == 0
    assert bench.calls()[-1] == "b"  # no picture is no verdict


def test_a_frame_that_cannot_be_checked_is_not_rendered(tmp_path, machine):
    bench = Bench(tmp_path, names=("a", "b"))
    (bench.source / "labels" / "b.txt").write_text(labels() + "0 0.44 0.104 0.125 0.125\n")

    assert bench.run() == 0

    assert bench.calls() == ["a"]
    assert "cannot be checked: box 3" in bench.manifest()["b.jpg"]["reason"]


@pytest.mark.parametrize("how", ["refuse", "move", "uncheckable"])
def test_a_picture_kept_before_leaves_the_set_when_a_later_run_rejects_it(tmp_path, machine, how):
    bench = Bench(tmp_path, names=("a", "b"))
    assert bench.run() == 0
    assert bench.kept() == ["a.jpg", "b.jpg"]

    label = bench.source / "labels" / "b.txt"
    label.write_text(labels() + ("0 0.44 0.104 0.125 0.125\n" if how == "uncheckable" else "\n"))
    bench.plan({"b": how})
    assert bench.run() == 0

    assert bench.manifest()["b.jpg"]["verdict"] == "rejected"
    assert bench.kept() == ["a.jpg"]  # the training reads the folders, not the manifest
    assert [p.name for p in (bench.target / "labels").iterdir()] == ["a.txt"]


def drop_guardrail(bench: Bench) -> None:
    folder = bench.models / "models--Qwen--Qwen3Guard-Gen-0.6B"
    (folder / "snapshots" / "abc" / "model.safetensors").unlink()


def dead_checkpoint_link(bench: Bench) -> None:
    _, repo, revision, name = ca.CHECKPOINTS[0]
    weights = bench.models / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / name
    weights.unlink()
    weights.symlink_to("../../../../blobs/gone")


@pytest.mark.parametrize(
    ("spoil", "why"),
    [
        (lambda b, m: (b.env / "bin" / "python").unlink(), "environment missing: no Python"),
        (lambda b, m: (b.checkout / "examples" / "inference.py").unlink(), "no NVIDIA checkout"),
        (lambda b, m: dead_checkpoint_link(b), "checkpoint missing: nvidia/Cosmos-Transfer2.5-2B"),
        (lambda b, m: drop_guardrail(b), "guardrail missing: Qwen/Qwen3Guard-Gen-0.6B"),
        (lambda b, m: m.setattr(ca, "training_running", lambda: True), "a training is running"),
        (lambda b, m: m.setenv("CUDA_VISIBLE_DEVICES", ""), "the GPU is hidden"),
        (lambda b, m: m.setattr(ca, "free_gb", lambda: 51.0), "only 51 GB of memory are free"),
    ],
    ids=["env", "checkout", "checkpoint", "guardrail", "training", "no-gpu", "memory"],
)
def test_blocked_names_its_reason_and_writes_nothing(
    tmp_path, machine, monkeypatch, capsys, spoil, why
):
    bench = Bench(tmp_path)
    spoil(bench, monkeypatch)

    assert bench.run() == 0

    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("blocked: ") and why in last
    assert not bench.out.exists() and not bench.calls()


def test_a_dry_run_says_what_it_would_do_and_writes_nothing(tmp_path, machine, monkeypatch, capsys):
    bench = Bench(tmp_path)
    monkeypatch.setattr(ca, "training_running", lambda: True)

    assert bench.run("--dry-run") == 0

    printed = capsys.readouterr().out
    assert "3 to render" in printed and "3 pictures" in printed
    assert "about 0.1 h" in printed  # 120 s to load and 100 s a picture
    assert "now: blocked: a training is running" in printed
    assert not bench.out.exists() and not bench.calls()


def test_a_stopped_run_stops_the_model_and_goes_on_later(tmp_path, machine):
    bench = Bench(tmp_path, names=("a", "b"))
    bench.plan({"b": "hang"})
    driver = (
        "import sys; from workshop import cosmos_augment as ca\n"
        "ca.training_running = lambda: False; ca.free_gb = lambda: 100.0; ca.POLL_SECONDS = 0.05\n"
        "sys.exit(ca.main(sys.argv[1:]))"
    )
    program = subprocess.Popen([sys.executable, "-c", driver, *bench.argv()], cwd=REPO)
    try:
        deadline = time.monotonic() + 60
        while not (bench.target / "manifest.json").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        program.send_signal(signal.SIGTERM)
        assert program.wait(timeout=60) == 130
    finally:
        program.kill()
    with pytest.raises(ProcessLookupError):
        os.kill(int((bench.checkout / "pid").read_text()), 0)
    assert list(bench.manifest()) == ["a.jpg"]

    bench.plan({})
    assert bench.run() == 0
    assert bench.calls()[-1] == "b"
    assert bench.kept() == ["a.jpg", "b.jpg"]


def test_a_split_layout_keeps_the_split(tmp_path, machine):
    bench = Bench(tmp_path, names=())
    for split in ("train", "val"):
        (bench.source / "images" / split).mkdir()
        (bench.source / "labels" / split).mkdir()
        Image.fromarray(scene()).save(bench.source / "images" / split / "x.jpg", quality=95)
        (bench.source / "labels" / split / "x.txt").write_text(labels())
    (bench.source / "images" / "train" / "unlabelled.jpg").write_bytes(b"not training data")

    assert bench.run() == 0

    assert (bench.target / "images" / "val" / "x.jpg").is_file()
    assert (bench.target / "labels" / "val" / "x.txt").is_file()
    assert sorted(bench.manifest()) == ["train/x.jpg", "val/x.jpg"]


def test_what_it_refuses(tmp_path):
    bench = Bench(tmp_path)
    assert ca.main(["--out", str(tmp_path / "out")]) == 2
    assert ca.main(["--sdg", str(tmp_path / "absent"), "--out", str(tmp_path / "out")]) == 2
    assert ca.main(["--sdg", str(bench.source), "--out", str(bench.source)]) == 2
    twice = ["--sdg", str(bench.source), "--sdg", str(bench.source)]
    assert ca.main([*twice, "--out", str(tmp_path / "out")]) == 2
