"""``python3 -m gpu_host install SET``: a set of programs in a folder of its own, then the proof.

Runs as an ordinary user and touches nothing outside that folder. An installation that was cut
off is finished by running it again.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .tracks import Track

REPO = Path(__file__).resolve().parents[1]
REQUIREMENTS = Path(__file__).resolve().parent / "requirements"
PYTHON = "3.12"
#: Also in ``scripts/isaacsim-headless.sh`` and ``isaacsim-rdp.sh``, which start it.
ISAAC = "6.2.0"
ISAAC_IMAGE = f"nvcr.io/nvidia/isaac-sim:{ISAAC}"


class InstallError(RuntimeError):
    """The set was not installed; the message says why."""


def users_of(env: Path, proc: Path = Path("/proc")) -> list[int]:
    """The programs that run from ``env``: new files under a running training would break it."""
    mark = f"{env.resolve()}/"
    found = []
    for maps in proc.glob("[0-9]*/maps"):
        try:
            if mark in maps.read_text(encoding="utf-8", errors="replace"):
                found.append(int(maps.parent.name))
        except OSError:  # it has ended, or belongs to somebody else
            continue
    return sorted(found)


def _do(command: Sequence[str | Path]) -> None:
    words = [str(word) for word in command]
    print(f"+ {shlex.join(words)}", flush=True)
    try:
        status = subprocess.call(words)
    except FileNotFoundError as exc:
        raise InstallError(f"{words[0]} is not installed") from exc
    if status != 0:
        raise InstallError(f"{Path(words[0]).name} ended with {status}; run the same again")


def find_uv() -> str:
    """uv, also where its own installer puts it: a shell over ssh often lacks that folder."""
    uv = shutil.which("uv") or shutil.which("uv", path=str(Path.home() / ".local" / "bin"))
    if uv is None:
        raise InstallError("uv is missing: https://docs.astral.sh/uv/getting-started/installation")
    return uv


def _new_env(env: Path) -> tuple[str, Path]:
    """``env`` as a Python environment, new or as it is: the uv that made it, and its Python."""
    uv = find_uv()
    env.parent.mkdir(parents=True, exist_ok=True)
    _do([uv, "venv", "--python", PYTHON, "--allow-existing", env])
    return uv, env / "bin" / "python"


def _training(track: Track, env: Path) -> int:
    uv, python = _new_env(env)
    lock = REQUIREMENTS / f"training-{track.name}.txt"
    _do([uv, "pip", "sync", "--python", python, "--torch-backend", track.torch_backend, lock])
    return subprocess.call([str(python), "-m", "gpu_host.proof"], cwd=REPO)


def _isaac(track: Track, env: Path) -> int:
    if track.machine == "x86_64":
        _do(["docker", "pull", ISAAC_IMAGE])
        return 0
    # NVIDIA's container gave black pictures on the Thor (6.0); this version from its package index
    # renders there.
    uv, python = _new_env(env)
    nvidia = [
        "--extra-index-url",
        "https://pypi.nvidia.com",
        "--index-strategy",
        "unsafe-best-match",
    ]
    package = f"isaacsim[all,extscache]=={ISAAC}.0"
    _do([uv, "pip", "install", "--python", python, *nvidia, "--prerelease", "allow", package])
    return 0


SETS = {"training": _training, "isaac": _isaac}


def install(track: Track, name: str) -> int:
    """Install the set ``name`` for ``track``; the exit status of its proof."""
    env = track.envs_dir() / name
    if users := users_of(env):
        raise InstallError(f"{env} is in use by process {', '.join(map(str, users))}")
    return SETS[name](track, env)
