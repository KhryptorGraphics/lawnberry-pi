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
from datetime import UTC, datetime
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from .halow_link_service import HaLowLinkService

logger = logging.getLogger(__name__)

_FD = "docs/2026-10-30-software-only-dual-controller-failover-design.md"
_TP = "docs/tractor-platform.md"

DOCUMENTED_RESPONSE: tuple[str, ...] = (
    f"Latch the fault and revoke run, PTO and movement permission ({_FD} line 121).",
    "Request PTO OFF and ENGINE OFF on the surviving controller's own outputs, without "
    f"waiting for the peer ({_FD} line 122; constitution Principle VI).",
    "Request both levers NEUTRAL and throttle IDLE only on outputs the survivor controls; "
    f"otherwise report NEUTRAL_NOT_COMMANDABLE ({_FD} line 123).",
    "The engine is shut off on a controller fault. An E-stop is different: there the engine "
    "keeps running (decision D5; constitution Principle VI).",
    f"Stay latched after the peer returns, until a deliberate human re-arm ({_FD} lines 110, 125).",
)

# Why a lost peer stops nothing now (ControllerLinkService.not_acting). Reported first in
# Failover.needed_to_act, where the Controllers page reads it.
NOT_JOINED = "The backend has not joined the controller link to the mower yet."
SWITCHED_OFF = (
    "The stop on a lost peer is switched off (config/tractor.yaml interlocks.stop_on_peer_loss: "
    "false), against the owner's ruling R36."
)
PLATFORM_OFF = (
    "The mower platform is not enabled (config/tractor.yaml), so nothing is driven and there is "
    "nothing to stop. Once it is enabled, a lost peer stops the mower (owner ruling R36)."
)
NEEDED_TO_ACT: tuple[str, ...] = (
    f"The engine-stop contact form and its wiring ({_TP} Open decisions 2).",
    f"The relay coil supply and the relay GPIO pins ({_TP} Open decisions 3 and 5).",
    f"A designed and verified PTO contact for each controller ({_TP} Open decisions 8).",
    "The inter-controller transport, addresses, port and shared key (config/controllers.yaml).",
)

FAILOVER_DETAIL: dict[FailoverState, str] = {
    FailoverState.BOOT_DISARMED: (
        "Waiting for a two-way heartbeat: the peer has not yet echoed this session."
    ),
    FailoverState.PEER_VALIDATED: "Two-way heartbeat established with the peer.",
    FailoverState.RUN_AUTHORIZED: "Run authorized.",
    FailoverState.FAULT_LATCHED: (
        "Peer fault latched. The latch stays until a deliberate re-arm, also after the peer "
        "returns."
    ),
}
_LATCHED_ACTING = (
    " This controller stops the mower on it: authorisation revoked, blade off, levers neutral, "
    "throttle idle. Authorise is refused until the re-arm."
)


def failover_detail(state: FailoverState, not_acting: str | None) -> str:
    """The state in plain words, with what a latched fault does, or why it does nothing."""
    detail = FAILOVER_DETAIL[state]
    if state is FailoverState.FAULT_LATCHED:
        detail += f" No output was commanded. {not_acting}" if not_acting else _LATCHED_ACTING
    return detail


def needed_to_act(not_acting: str | None) -> list[str]:
    return [not_acting, *NEEDED_TO_ACT] if not_acting else [*NEEDED_TO_ACT]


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


_halow_link: HaLowLinkService | None = None

_PEER_LINK = (
    "The peer controller's HaLow link (the Libre Alta's, when this is the Pi) is not "
    "observable from this controller: the heartbeat does not carry it, and each controller "
    "reports only its own."
)


def bind_halow_link_service(service: HaLowLinkService | None) -> None:
    """Bind (or unbind, with None) the HaLow link service whose status this report carries."""
    global _halow_link
    _halow_link = service


def _stale_after_s(service: HaLowLinkService) -> float:
    """A status not refreshed for three check cycles means the monitor is not running."""
    return 3 * (service.cfg.check_interval_s + service.cfg.probe_timeout_s)


def halow_status(now: datetime | None = None) -> Halow:
    """HaLow link block: this controller's link from the bound service; the peer's is absent.

    Fields the service has not measured stay null: before the first check, and on a host
    with no HaLow interface, nothing was probed, so association (with its SSID, BSSID and
    expected-AP verdict), reachability, route, round trip and counters are not reported even
    though the service's snapshot defaults them. The configured probe address and expected
    SSID are always reported.
    """
    peer = HalowLink(state="unavailable")
    service = _halow_link
    if service is None:
        return Halow(
            state="unavailable",
            detail="The HaLow link service is not running in this backend, so no link is "
            "reported. " + _PEER_LINK,
            links=HalowLinks(local=HalowLink(state="unavailable"), peer=peer),
        )

    st = service.status
    checked = st.last_checked is not None
    probed = checked and st.interface is not None
    local = HalowLink(
        state=str(st.state),
        interface=st.interface,
        associated=st.associated if probed else None,
        ssid=st.ssid if probed else None,
        bssid=st.bssid if probed else None,
        expected_ssid=st.expected_ssid or service.cfg.expected_ssid,
        on_expected_ap=st.on_expected_ap if probed else None,
        peer_reachable=st.peer_reachable if probed else None,
        peer_addr=st.peer_addr or service.cfg.peer_addr,
        route_dev=st.route_dev if probed else None,
        beyond_addr=st.beyond_addr if probed else None,
        beyond_reachable=st.beyond_reachable if probed else None,
        beyond_failures=st.beyond_failures if probed else None,
        rtt_ms=st.rtt_ms if probed else None,
        consecutive_failures=st.consecutive_failures if probed else None,
        reconnect_attempts=st.reconnect_attempts if probed else None,
        last_error=st.last_error,
        last_change=st.last_change,
        last_checked=st.last_checked,
        recovery_mode="actuate" if service.cfg.enable_recovery else "observe",
        recovery_permitted=st.recovery_permitted,
    )

    if not checked:
        local_sentence = "This controller's HaLow link has not been checked yet."
    else:
        now = now or datetime.now(UTC)
        age_s = max(0.0, (now - st.last_checked).total_seconds())
        local_sentence = f"This controller's HaLow link is {st.state}"
        local_sentence += f" ({st.last_error})." if st.last_error else "."
        if age_s > _stale_after_s(service):
            local_sentence += (
                f" The last check is {age_s:.0f} s old (checks run every "
                f"{service.cfg.check_interval_s:g} s), so this status is stale: the link "
                "monitor may have stopped."
            )
    return Halow(
        state=local.state,
        detail=f"{local_sentence} {_PEER_LINK}",
        links=HalowLinks(local=local, peer=peer),
    )


__all__ = [
    "DOCUMENTED_RESPONSE",
    "FAILOVER_DETAIL",
    "NEEDED_TO_ACT",
    "SWITCHED_OFF",
    "bind_halow_link_service",
    "failover_detail",
    "halow_status",
    "measure_identity",
    "mux_status",
    "needed_to_act",
    "relay_chain",
]
