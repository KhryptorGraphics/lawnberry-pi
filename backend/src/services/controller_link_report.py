"""Read-only facts for the controller-status payload.

Host identity (measured), the documented response to a peer fault (quoted, not
acted on), and the parts of the dual-controller wiring that are not decided
and are therefore reported as ``not_wired`` / ``no_readback`` instead of being
guessed. Line numbers refer to the documents as of 2026-11-22.
"""

from __future__ import annotations

import logging
import shutil
import socket
import subprocess
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

from ..models.controller_link import (
    ControllerRelays,
    FailoverState,
    Halow,
    HalowLink,
    HalowLinks,
    MuxSource,
    RelayChain,
    RelayState,
    ServoMux,
)

logger = logging.getLogger(__name__)

_FD = "docs/2026-10-30-software-only-dual-controller-failover-design.md"
_TP = "docs/tractor-platform.md"

DOCUMENTED_RESPONSE: tuple[str, ...] = (
    f"Latch the fault and revoke run, starter, PTO and movement permission ({_FD} line 121).",
    "Request PTO OFF and ENGINE OFF on the surviving controller's own outputs, without "
    f"waiting for the peer ({_FD} line 122; constitution Principle VI).",
    "Request both levers NEUTRAL and throttle IDLE only on outputs the survivor controls; "
    f"otherwise report NEUTRAL_NOT_COMMANDABLE ({_FD} line 123).",
    "The engine is shut off on a controller fault. An E-stop is different: there the engine "
    "keeps running (decision D5; constitution Principle VI).",
    f"Stay latched after the peer returns, until a deliberate human re-arm ({_FD} lines 110, 125).",
)

NEEDED_TO_ACT: tuple[str, ...] = (
    "An owner decision to couple peer loss to the stop path. This phase only reports it.",
    f"The engine-stop contact form and its wiring ({_TP} Open decisions 2).",
    f"The relay coil supply and the relay GPIO pins ({_TP} Open decisions 3 and 5).",
    f"A designed and verified PTO contact for each controller ({_TP} Open decisions 8).",
    "The inter-controller transport, addresses, port and shared key (config/controllers.yaml).",
    "A fault latch that survives a restart. This one is held in memory only.",
)

FAILOVER_DETAIL: dict[FailoverState, str] = {
    FailoverState.BOOT_DISARMED: (
        "Waiting for a two-way heartbeat: the peer has not yet echoed this session."
    ),
    FailoverState.PEER_VALIDATED: "Two-way heartbeat established with the peer.",
    FailoverState.RUN_AUTHORIZED: "Run authorized.",
    FailoverState.FAULT_LATCHED: (
        "Peer fault latched. Observe-only: no output was commanded. The latch stays until a "
        "deliberate re-arm, also after the peer returns."
    ),
}


@lru_cache(maxsize=1)
def _git_commit() -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [git, "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def measure_identity() -> dict[str, Any]:
    """Hostname, board model, package version and commit of this controller (None if unreadable)."""
    try:
        board = Path("/proc/device-tree/model").read_text().strip("\x00\n ") or None
    except OSError:
        board = None
    try:
        version: str | None = metadata.version("lawnberry-pi")
    except metadata.PackageNotFoundError:
        version = None
    return {
        "hostname": socket.gethostname() or None,
        "board_model": board,
        "version": version,
        "commit": _git_commit(),
    }


def mux_status(simulated: bool) -> ServoMux:
    """Steering-source multiplexer (Pololu #2806). There is no read-back of its select line."""
    if simulated:
        return ServoMux(
            source=MuxSource.PI,
            detail="Simulated: the Pi 5 (master input) is the normal steering source.",
            simulated=True,
        )
    return ServoMux(
        source=MuxSource.NOT_WIRED,
        detail=(
            "The select line cannot be read. Only the Alta writes it, from a PCA9685 whose I2C "
            f"bus and address are not decided, and the multiplexer supply is not chosen ({_TP} "
            "Open decisions 4 and 6)."
        ),
        simulated=False,
    )


_ENGINE_STOP = RelayState(
    commanded="not_wired",
    contact="not_wired",
    detail=(
        "No engine-stop output exists in the config or the code. The contact form is blocked "
        f"on inspection of the mower ({_TP} Open decisions 2)."
    ),
)


def relay_chain() -> RelayChain:
    """Blade (PTO) and engine-stop outputs per controller, as far as anything is known."""
    from .tractor_service import get_tractor_service  # lazy: avoids an import cycle at startup

    caveat = (
        " No contact read-back exists. Whether this output is a permission contact or the "
        f"engaging contact is not decided (conflict C1, {_TP} Open decisions 5 and 8)."
    )
    tractor = get_tractor_service()
    if tractor.enabled:
        on = tractor.get_state().blade_engaged
        local_pto = RelayState(
            commanded="on" if on else "off",
            contact="no_readback",
            detail="Last state this controller commanded on its blade output "
            "(config/tractor.yaml relays.blade_pto)." + caveat,
        )
    else:
        local_pto = RelayState(
            commanded="not_configured",
            contact="no_readback",
            detail="The tractor platform is disabled (config/tractor.yaml enabled: false), "
            "so no blade output is driven." + caveat,
        )
    peer_pto = RelayState(
        commanded="unknown",
        contact="no_readback",
        detail="The heartbeat does not carry the peer's output state, and the peer's PTO "
        "contact is not in the verified inventory.",
    )
    return RelayChain(
        local=ControllerRelays(pto=local_pto, engine_stop=_ENGINE_STOP),
        peer=ControllerRelays(pto=peer_pto, engine_stop=_ENGINE_STOP),
    )


def halow_status() -> Halow:
    """HaLow link block. Empty until the HaLow link service is merged into this branch."""
    detail = (
        "The HaLow link service is not on this branch (it is on feat/halow-reconnect-resilience). "
        "Each controller will report its own link here."
    )
    link = HalowLink(state="unavailable")
    return Halow(
        state="unavailable",
        detail=detail,
        links=HalowLinks(local=link, peer=link.model_copy()),
    )


__all__ = [
    "DOCUMENTED_RESPONSE",
    "FAILOVER_DETAIL",
    "NEEDED_TO_ACT",
    "halow_status",
    "measure_identity",
    "mux_status",
    "relay_chain",
]
