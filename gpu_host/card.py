"""What the graphics card is, how much of it is free, and how to use it without pushing others out.

On the V100 server the card is shared: a switcher there loads and unloads the owner's language
models and hands out leases on a socket. A lease is an open connection: it answers ``ok`` once
no model is in use (an idle one is unloaded first) or ``busy <why>``, and ends when the connection
closes, however the program ends. It counts as a request of Ollama's, so it does not keep Ollama
off: its models stay on the card, and it can load one beside the work. A machine without a switcher
(the Thor) only has to have the memory; one whose switcher does not answer is busy.
"""

from __future__ import annotations

import contextlib
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

#: The switcher waits up to five minutes for a model in use before it says busy.
LEASE_TIMEOUT_S = 330.0
RETRY_S = 30.0


class CardError(RuntimeError):
    """There is no card this machine can use now; the message says why."""


class CardBusy(CardError):
    """The card is there, but somebody else has it or too much of it."""


@dataclass(frozen=True, slots=True)
class Card:
    name: str
    #: Compute capability, "7.0" for Volta: CUDA code compiled for others does not run.
    capability: str
    driver: str
    free_mib: int
    #: What each program on the card holds: ``(pid, program, MiB)``.
    users: list[tuple[int, str, int]] = field(default_factory=list)

    def who(self) -> str:
        return (
            ", ".join(f"{Path(name).name} ({mib} MiB)" for _, name, mib in self.users) or "nobody"
        )


def _smi(*query: str) -> list[list[str]]:
    try:
        done = subprocess.run(
            ["nvidia-smi", *query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CardError(f"nvidia-smi does not answer: {exc}") from exc
    if done.returncode != 0:
        # Also what a card says that has been handed to a virtual machine (vfio-pci).
        why = (done.stdout + done.stderr).strip().splitlines() or ["no reason given"]
        raise CardError(f"no graphics card for this system: {why[0]}")
    return [[c.strip() for c in line.split(",")] for line in done.stdout.splitlines() if line]


def own_memory_free() -> int | None:
    """MiB free on a card with memory of its own; None on the Thor, whose card uses the system's."""
    rows = _smi("--query-gpu=memory.free")
    return int(rows[0][0]) if rows and rows[0][0].isdigit() else None


def _available_mib(meminfo: str = "/proc/meminfo") -> int:
    for line in Path(meminfo).read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise CardError(f"{meminfo} does not say how much memory is available")


def read_card() -> Card:
    """The first card as it is this moment."""
    rows = _smi("--query-gpu=name,compute_cap,driver_version,memory.free")
    if not rows:
        raise CardError("nvidia-smi lists no graphics card")
    name, capability, driver, free = rows[0][:4]
    users = [
        (int(pid), program, int(mib) if mib.isdigit() else 0)
        for pid, program, mib in _smi("--query-compute-apps=pid,process_name,used_memory")
    ]
    # The Thor's card has no memory of its own and answers "[N/A]": it is the system's.
    return Card(name, capability, driver, int(free) if free.isdigit() else _available_mib(), users)


def _ask_switcher(path: str) -> socket.socket:
    connection = socket.socket(socket.AF_UNIX)
    connection.settimeout(LEASE_TIMEOUT_S)
    try:
        connection.connect(path)
        with connection.makefile("rb") as reader:
            answer = reader.readline().decode(errors="replace").strip()
    except OSError as exc:
        connection.close()
        raise CardBusy(
            f'the model switcher does not answer on {path}: {exc} (LB_GPU_LEASE="" says that this '
            "machine has none)"
        ) from exc
    if answer != "ok":
        connection.close()
        raise CardBusy(f"the model switcher says: {answer or 'nothing'}")
    connection.set_inheritable(True)  # for the command that ``gpu_host run`` becomes
    return connection


def _all_still_there(then: Card, card: Callable[[], Card]) -> bool:
    """Whether every program that was on the card ``then`` still holds what it held."""
    try:
        now = {pid: mib for pid, _, mib in card().users}
    except CardError:
        return False  # lent to a virtual machine: they had to leave it
    return bool(then.users) and all(now.get(pid, -1) >= mib for pid, _, mib in then.users)


@contextlib.contextmanager
def lease(
    needs_mib: int,
    switcher: str,
    *,
    wait_s: float = 0.0,
    say: Callable[[str], None] = print,
    card: Callable[[], Card] = read_card,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[Card]:
    """Hold the card with ``needs_mib`` free on it, or ``CardBusy`` after ``wait_s``.

    ``switcher`` is ``Track.switcher()``. Nobody's program is stopped: what does not fit waits.
    """
    deadline = clock() + wait_s
    while True:
        held = None
        try:
            if switcher:
                held = _ask_switcher(switcher)
            found = card()
            if found.free_mib >= needs_mib:
                break
            raise CardBusy(
                f"{found.free_mib} MiB of the card are free and {needs_mib} are needed; "
                f"on it: {found.who()}"
            )
        except CardBusy as exc:
            if held is not None:
                held.close()
            if clock() + RETRY_S > deadline:
                raise
            say(f"waiting for the card: {exc}")
            sleep(RETRY_S)
            # Who is on the card beside a lease does not leave it for the next one, and every lease
            # starts the five idle minutes again after which the switcher takes Ollama's model off.
            while held and clock() + RETRY_S <= deadline and _all_still_there(found, card):
                sleep(RETRY_S)
    try:
        yield found
    finally:
        if held is not None:
            held.close()
