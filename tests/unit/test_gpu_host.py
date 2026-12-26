"""``gpu_host``: the two GPU machines, the card they share with others, and the rule that every GPU
part of the project has its place on both (owner ruling R38)."""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from gpu_host import __main__ as command
from gpu_host import card as cards
from gpu_host import install
from gpu_host.card import Card, CardBusy, CardError, lease
from gpu_host.parts import PARTS
from gpu_host.tracks import TRACKS, NoTrack, detect

REPO = Path(__file__).resolve().parents[2]


def a_card(free_mib=20_000, capability="7.0", users=()) -> Card:
    return Card("Tesla", capability, "580.1", free_mib, list(users))


# ------------------------------------------------------------------ which machine this is
@pytest.mark.parametrize(
    ("machine", "capability", "track"), [("aarch64", "11.0", "thor"), ("x86_64", "7.0", "v100")]
)
def test_a_machine_is_known_by_its_processor_and_card(machine, capability, track):
    assert detect(machine, lambda: a_card(capability=capability)).name == track


@pytest.mark.parametrize(("machine", "capability"), [("x86_64", "8.6"), ("aarch64", "7.0")])
def test_any_other_machine_is_refused_by_name(machine, capability):
    with pytest.raises(NoTrack, match=rf"Tesla .*{capability}.* on {machine}"):
        detect(machine, lambda: a_card(capability=capability))


def test_a_machine_without_a_working_card_is_refused_with_the_reason():
    def gone():
        raise CardError("no graphics card for this system: No devices were found")

    with pytest.raises(NoTrack, match="No devices were found"):
        detect("x86_64", gone)


def test_the_thors_card_has_the_free_memory_of_the_system(monkeypatch):
    """Its card shares the memory with the processor, and nvidia-smi has no number for it."""
    answers = {
        "--query-gpu=name,compute_cap,driver_version,memory.free": [
            ["NVIDIA Thor", "11.0", "595.113", "[N/A]"]
        ],
        "--query-compute-apps=pid,process_name,used_memory": [["12", "/usr/bin/python", "[N/A]"]],
    }
    monkeypatch.setattr(cards, "_smi", lambda query: answers[query])
    monkeypatch.setattr(cards, "_available_mib", lambda: 58_000)

    found = cards.read_card()

    assert (found.free_mib, found.who()) == (58_000, "python (0 MiB)")


# ------------------------------------------------------------------ the shared card
class Switcher:
    """The V100 server's model switcher: one answer per connection, a lease while it is open."""

    def __init__(self, path: Path, answers: list[str]):
        self.asked = self.held = 0
        self.given_back = threading.Event()
        self._server = socket.socket(socket.AF_UNIX)
        self._server.bind(str(path))
        self._server.listen()
        self._thread = threading.Thread(target=self._serve, args=(answers,), daemon=True)
        self._thread.start()

    def _serve(self, answers: list[str]) -> None:
        for answer in answers:
            connection, _ = self._server.accept()
            self.asked += 1
            with connection:
                self.held += answer == "ok"
                connection.sendall(f"{answer}\n".encode())
                connection.recv(1)  # returns when the other side closes
                self.held -= answer == "ok"
            if answer == "ok":
                self.given_back.set()
        self._server.close()

    def close(self) -> None:
        self._thread.join(timeout=5)


@pytest.fixture
def there(tmp_path) -> str:
    """Where the switcher listens."""
    return str(tmp_path / "s")


@pytest.fixture
def switcher(there):
    started = []

    def start(*answers: str) -> Switcher:
        started.append(Switcher(Path(there), list(answers)))
        return started[-1]

    yield start
    for one in started:
        one.close()


def quiet(_text: str) -> None:
    pass


def test_the_card_is_held_for_the_work_and_given_back_after_it(switcher, there):
    server = switcher("ok")

    with lease(15_000, there, card=a_card, say=quiet):
        assert server.held == 1 and not server.given_back.is_set()

    assert server.given_back.wait(5)


def test_a_failure_of_the_work_gives_the_card_back_too(switcher, there):
    server = switcher("ok")

    with pytest.raises(ZeroDivisionError), lease(15_000, there, card=a_card, say=quiet):
        _ = 1 / 0

    assert server.given_back.wait(5)


def test_a_language_model_in_use_keeps_the_card(switcher, there):
    switcher("busy qwen is answering")

    with (
        pytest.raises(CardBusy, match="qwen is answering"),
        lease(15_000, there, card=a_card, say=quiet),
    ):
        pytest.fail("the card was taken from somebody")


def test_a_silent_switcher_keeps_the_card_too(there):
    """It may be starting: free memory says nothing about the model it loads next."""
    with (
        pytest.raises(CardBusy, match="does not answer"),
        lease(15_000, there, card=a_card, say=quiet),
    ):
        pytest.fail("it started without asking")


def test_it_waits_for_its_turn_as_long_as_it_was_told_to(switcher, there):
    switcher("busy qwen is answering", "busy qwen is answering", "ok")
    now, waited, said = [0.0], [], []

    def sleep(seconds: float) -> None:
        waited.append(seconds)
        now[0] += seconds

    clock = {"sleep": sleep, "clock": lambda: now[0]}
    with lease(15_000, there, wait_s=600, card=a_card, say=said.append, **clock):
        pass

    assert len(waited) == 2 and "qwen is answering" in said[0]


def test_a_card_without_room_is_given_back_and_the_holder_named(switcher, there):
    """The lease covers the language models only; other programs can sit on the card as well."""
    server = switcher("ok")
    full = a_card(free_mib=600, users=[(7, "/opt/renderer", 31_000)])

    with (
        pytest.raises(CardBusy, match=r"600 MiB .* 15000 .*renderer \(31000 MiB\)"),
        lease(15_000, there, card=lambda: full, say=quiet),
    ):
        pytest.fail("it started without room")

    assert server.given_back.wait(5)


FULL = a_card(free_mib=600, users=[(7, "ollama", 31_000)])


@pytest.mark.parametrize(
    "looks",
    [
        [FULL, FULL, FULL, a_card()],
        [FULL, FULL, a_card(free_mib=600, users=[(7, "ollama", 900), (9, "another", 30_000)])],
        [FULL, FULL, CardError("lent to a virtual machine")],
        [a_card(free_mib=600), a_card(free_mib=600)],
    ],
    ids=["it left", "it holds less", "the card is lent", "nobody is named"],
)
def test_while_all_stay_that_a_lease_did_not_move_no_other_is_taken(switcher, there, looks):
    """Every lease starts the five idle minutes again after which the switcher takes Ollama's model
    off the card. Two jobs that kept asking would hold it there as long as they wait."""
    server = switcher("ok", "ok")
    seen, asked, now = iter([*looks, a_card()]), [], [0.0]

    def look() -> Card:
        asked.append(server.asked)
        card = next(seen)
        if isinstance(card, CardError):
            raise card
        return card

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with lease(
        15_000, there, wait_s=600, card=look, say=quiet, sleep=sleep, clock=lambda: now[0]
    ) as found:
        assert found.free_mib == 20_000

    assert asked == [1] * len(looks) + [2]


def test_a_card_that_stays_full_is_given_up_in_time(switcher, there):
    switcher("ok", "ok")
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    clock = {"sleep": sleep, "clock": lambda: now[0]}
    with (
        pytest.raises(CardBusy, match=r"ollama \(31000 MiB\)"),
        lease(15_000, there, wait_s=600, card=lambda: FULL, say=quiet, **clock),
    ):
        pytest.fail("it started without room")

    assert 570 < now[0] <= 600


def test_a_machine_without_a_switcher_only_needs_the_room(monkeypatch):
    monkeypatch.delenv("LB_GPU_LEASE", raising=False)
    thor, v100 = TRACKS["thor"], TRACKS["v100"]
    assert v100.switcher()
    with lease(15_000, thor.switcher(), card=a_card, say=quiet) as found:
        assert found.free_mib == 20_000

    monkeypatch.setenv("LB_GPU_LEASE", "")  # a V100 server without one
    assert v100.switcher() == ""


# ------------------------------------------------------------------ the command
RUN = [sys.executable, "-m", "gpu_host", "--track"]


def run(*args: str) -> subprocess.CompletedProcess[str]:
    """In a process of its own, because it becomes the command it starts."""
    return subprocess.run([*RUN, *args], cwd=REPO, capture_output=True, text=True, timeout=60)


def test_a_part_that_cannot_run_here_is_refused_and_says_where_it_can():
    done = run("thor", "run", "hailo-conversion", "--", "echo", "started")

    assert (done.returncode, done.stdout) == (command.REFUSED, "")
    assert "V100 server" in done.stderr


def test_the_command_gets_its_own_options_and_its_status_comes_back():
    """``--wait`` is ours, everything behind the first ``--`` is the command's."""
    theirs = ["sh", "-c", 'echo "$@"; exit 7', "sh", "--wait", "9", "--", "x"]

    done = run("v100", "run", "scoring", "--wait", "5", "--", *theirs)

    assert (done.returncode, done.stdout) == (7, "--wait 9 -- x\n")


def test_a_part_for_the_processors_does_not_see_the_card(monkeypatch):
    """No lease was taken for it: on the V100 server it could push a language model out."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    done = run("v100", "run", "scoring", "--", "sh", "-c", "echo [$CUDA_VISIBLE_DEVICES]")

    assert done.stdout == "[]\n"


def test_the_card_is_held_until_the_command_itself_ends(switcher, there, tmp_path):
    """Also when somebody stops it by its number: a training that ran on without its lease would
    share the card with a language model."""
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\ncase "$1" in *gpu=*) echo "Tesla, 7.0, 580.1, 20000";; esac\n')
    smi.chmod(0o755)
    server = switcher("ok")
    work = ["sh", "-c", "echo $$ $LB_GPU_PART; exec sleep 20"]

    with subprocess.Popen(
        [*RUN, "v100", "run", "cutline-training", "--", *work],
        cwd=REPO,
        env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "LB_GPU_LEASE": there},
        stdout=subprocess.PIPE,
        text=True,
    ) as training:
        # One process: whoever stops what was started stops the work, and the lease with it.
        assert training.stdout.readline() == f"{training.pid} cutline-training\n"
        assert server.held == 1 and not server.given_back.wait(0.3)
        training.terminate()
        assert training.wait(5) == -signal.SIGTERM
    assert server.given_back.wait(5)


def test_work_on_the_processors_goes_on_while_the_card_is_away(tmp_path):
    """The V100 is lent to a virtual machine at times; nvidia-smi fails then."""
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\nexit 9\n")
    smi.chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "LB": str(tmp_path)}

    def here(*args: str) -> subprocess.CompletedProcess[str]:
        words = [sys.executable, "-m", "gpu_host", *args]
        return subprocess.run(words, cwd=REPO, env=env, capture_output=True, text=True, timeout=60)

    assert here("env", "training").stdout == f"{tmp_path}/envs/training\n"
    assert here("run", "scoring", "--", "echo", "scored").stdout == "scored\n"
    refused = here("run", "ground-training", "--", "echo", "trained")
    assert (refused.returncode, refused.stdout) == (command.REFUSED, "")


def test_an_environment_that_is_not_installed_is_named():
    done = run("v100", "run", "scoring", "--", "/none/bin/python")

    assert done.returncode == command.NOT_STARTED
    assert "/none/bin/python: No such file" in done.stderr


def test_an_environment_in_use_is_not_replaced(tmp_path, monkeypatch):
    """New files under a running training would end it, days in."""
    env = tmp_path / "envs" / "training"
    env.mkdir(parents=True)
    process = tmp_path / "proc" / "4711"
    process.mkdir(parents=True)
    (process / "maps").write_text(f"7f00-7f01 r-xp 0 08:01 1 {env}/lib/torch/libtorch.so\n")
    monkeypatch.setenv("LB", str(tmp_path))
    find = install.users_of
    monkeypatch.setattr(install, "users_of", lambda env: find(env, tmp_path / "proc"))
    monkeypatch.setitem(install.SETS, "training", lambda *_: pytest.fail("it was replaced"))

    with pytest.raises(install.InstallError, match="4711"):
        install.install(TRACKS["thor"], "training")


# ------------------------------------------------------------------ the rule: both machines
#: What a program says that uses a card, or starts one that does.
USES_A_CARD = re.compile(
    r"import torch|from torch|import onnxruntime|import tensorflow|from ultralytics|import warp"
    r"|import isaacsim|from isaacsim|isaac-sim:|CUDA_VISIBLE_DEVICES"
)
#: Sets up the owner's laptop, which helps out with trainings and belongs to no property.
NOT_A_PROPERTYS = {"scripts/setup_gpu_worker.sh"}


def test_every_program_that_uses_a_card_has_its_place_on_both_machines():
    users = {
        path.relative_to(REPO).as_posix()
        for folder in ("workshop", "thor", "scripts")
        for path in (REPO / folder).rglob("*")
        if path.suffix in (".py", ".sh") and USES_A_CARD.search(path.read_text(encoding="utf-8"))
    }
    listed = {name for part in PARTS for name in part.files}

    assert users - NOT_A_PROPERTYS - listed == set(), "add it to gpu_host/parts.py, for both"
    assert [name for name in sorted(listed) if not (REPO / name).is_file()] == []


def test_a_part_that_is_missing_on_one_machine_says_what_to_do():
    for part in PARTS:
        for track in TRACKS:
            how = part.on(track)
            assert how.needs_mib is not None or "run it on the" in how.note, (part.name, track)


def test_every_part_is_explained():
    page = (REPO / "docs" / "gpu-machines.md").read_text(encoding="utf-8")
    assert [part.name for part in PARTS if f"`{part.name}`" not in page] == []


def locked(track: str) -> dict[str, str]:
    lines = (install.REQUIREMENTS / f"training-{track}.txt").read_text(encoding="utf-8")
    return dict(re.findall(r"^([a-z0-9][a-z0-9._-]*)==(\S+)", lines, re.MULTILINE))


def test_both_machines_train_with_the_same_versions():
    """Only the CUDA under PyTorch differs, or a model would depend on where it was trained."""
    ours = [
        {
            name.replace("tensorflow-cpu", "tensorflow"): version.partition("+")[0]
            for name, version in locked(track).items()
            if not re.match(r"nvidia-|cuda-|triton", name)
        }
        for track in ("thor", "v100")
    ]
    differing = {
        name for name in ours[0].keys() | ours[1].keys() if ours[0].get(name) != ours[1].get(name)
    }
    assert differing == set()


@pytest.mark.parametrize("track", TRACKS.values(), ids=lambda track: track.name)
def test_pytorch_is_the_build_for_the_machines_card(track):
    assert locked(track.name)["torch"].partition("+")[2] == track.torch_backend


def test_the_v100s_convolutions_have_a_library_that_still_knows_the_card():
    """cuDNN 9.12 dropped Volta: it installs, and the first convolution fails."""
    version = locked("v100")["nvidia-cudnn-cu12"]
    assert tuple(map(int, version.split(".")[:2])) < (9, 12)


def test_the_launchers_start_the_isaac_that_is_installed():
    for name in ("isaacsim-headless.sh", "isaacsim-rdp.sh"):
        assert f"ISAACSIM_IMAGE:-{install.ISAAC_IMAGE}" in (REPO / "scripts" / name).read_text()
