"""Application-layer recovery for the HaLow (S1G) radio link.

This is the layer the HaLow work in ``hardware/halow/alta-pi/README.md`` calls
missing: the link can drop without the host noticing, and nothing retries.

**Why association state is not enough.** A station can stay *associated* to
the AP while nothing crosses the radio, and the address and routes can survive
a radio restart. The symptom seen in the field was "the link drops and never
comes back" while the client was associated and happy. So the monitor probes
the AP **over the radio**: the probe is bound to the HaLow interface
(``ping -I <iface>``), so an answer can only have crossed the radio.

**Why the route is not judged.** Both stations also have Wi-Fi on the same
house LAN (the Orange Pi access point's relay gives HaLow clients LAN
addresses), and the Wi-Fi route has the lower metric, so ``ip route get <AP>``
names the Wi-Fi interface on a perfectly healthy radio. The routing table
answers "which uplink carries ordinary traffic", not "does the radio work", so
the outgoing device is reported (``route_dev``) as information and never
decides the state. ``docs/halow-topology.md`` has the decision and the
measurements behind it.

**What it does.** Every check interval it:

1. resolves the HaLow interface (the one bound to a Morse Micro driver —
   ``morse_spi``, ``morse_sdio`` or the PCIe variant),
2. reads the association from ``iw dev <iface> link``: the access point's
   SSID and BSSID, and whether that SSID is the expected one
   (``HALOW_EXPECTED_SSID``),
3. when a peer is configured (``HALOW_PEER_ADDR``), reads which interface the
   routing table would use for it (information only) and probes it over the
   HaLow interface, measuring the round-trip time,
4. when the access point answered, probes one address behind it the same way:
   the gateway of the HaLow interface's own default route, or
   ``HALOW_BEYOND_ADDR``. An access point can answer for itself while it passes
   nothing on, and then the station is cut off with a perfect radio.

The verdict:

* ``UP`` - associated (to the expected SSID, when one is set) and the bound
  probe answered;
* ``DEGRADED`` - associated, but the bound probe went unanswered, or the
  station is on another SSID than the expected one, or the access point
  answers and nothing behind it did for ``failure_threshold`` checks. This last
  one is not the station's fault and restarting the station does not cure it,
  so it is counted apart and never starts recovery;
* ``DOWN`` - not associated (nothing is probed);
* ``UNKNOWN`` - nothing could be measured: no HaLow interface, no peer
  configured (it never probes an address it was not given), or the probe could
  not run on this host (no ``ping``, or no CAP_NET_RAW for its socket). These
  are facts about this host, not radio faults, so they never count as a failed
  check and never start recovery.

If the link is down it escalates, in order:

* **reattach address** - the peer's address on the HaLow subnet is lost on
  every radio restart, so it is re-applied (idempotent, harmless when
  already present);
* **restart the supplicant** - a supplicant that is alive but stuck (a
  persistently failing authentication puts it into ``SSID-TEMP-DISABLED``
  with a growing BSSID ignore-list) never associates on its own, and
  restarting it clears that state.

**There is no third step.** The ladder deliberately stops there. Cycling the
radio interface (``ip link set down``/``up``) is a driver-level reload of the
MM6108 on this driver, and a radio reload wedges the card - only a cold
power cycle clears it. The same rule forbids ``rmmod``/``modprobe morse``
and a warm reboot. Past the supplicant restart the service therefore
reports that a physical power cycle is required and stops, rather than
attempting something unsafe.

It never touches TX power: the FCC EIRP clamp has exactly one owner, and
two writers on the same clamp fight each other. It never reloads the morse
module either, for the same reason.

This service owns no hardware and is safe to run on a host with no HaLow
radio; it simply reports ``UNKNOWN``.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..core.off_loop import Lane
from ..models.halow_link import HaLowLinkStatus, LinkState

logger = logging.getLogger(__name__)

_PROBES = Lane("halow")

# The kernel driver that binds a netdev to a HaLow (Morse Micro) radio.
#
# The name varies with the transport and the card: the Alta's SPI card binds
# to ``morse_spi``, an SDIO card to ``morse_sdio``, and a PCIe card to its
# own name. Matching one exact name would leave the service blind on the
# other cards, so every known spelling is matched instead.
HALOW_DRIVER_TAGS = ("morse", "mm6108")

#: Reported, with the state UNKNOWN, while no peer address is configured.
PEER_NOT_CONFIGURED = "peer not configured (set HALOW_PEER_ADDR to the access point's address)"

#: `iw dev <iface> link` prints this when the station has an association.
_ASSOCIATED_RE = re.compile(r"^Connected to\s+([0-9a-fA-F:]{17})")

#: The same output's SSID line, ``\tSSID: orangepi4pro-halow0``. iw prints the
#: SSID as it prints it everywhere (a leading or trailing space and unprintable
#: bytes as ``\xNN``), so an expected SSID is compared with that printed form.
_SSID_RE = re.compile(r"^\s*SSID: (.*)$", re.MULTILINE)

#: `ip route get <addr>` prints the outgoing device as `... dev <name> ...`.
_ROUTE_DEV_RE = re.compile(r"\bdev\s+(\S+)")

#: `ip -4 route show table main default dev <iface>` prints `default via <addr> ...`.
_GATEWAY_RE = re.compile(r"^default\b.*?\bvia\s+(\d+\.\d+\.\d+\.\d+)", re.MULTILINE)

#: `ip -4 -o addr show dev <iface>` prints `inet <addr>/<len> scope ...`.
_ADDR_RE = re.compile(r"\binet\s+(\d+\.\d+\.\d+\.\d+)/(\d+)")

#: A single ICMP echo reply in iputils ping output: ``time=6.930 ms``.
_PING_REPLY_RE = re.compile(r"time=([0-9.]+)\s*ms")

#: iputils ping exits 1 when no reply came back and 2 on an error of its own
#: (no permission for its socket, an unknown host, a vanished interface).
_PING_ERROR_EXIT = 2

#: Strings that mean "this process was not allowed to do that", as opposed
#: to "the command failed". These are the exact messages the kernel and
#: systemd produce for the two recovery actuations:
#:   - ``ip addr add`` without CAP_NET_ADMIN:
#:     "RTNETLINK answers: Operation not permitted"
#:   - ``systemctl restart`` without a polkit grant:
#:     "Failed to restart ...: Interactive authentication required."
_PERMISSION_DENIED_MARKERS = (
    "operation not permitted",
    "permission denied",
    "interactive authentication required",
    "not authorized",
    "access denied",
)


def _is_permission_denied(message: str) -> bool:
    """True when ``message`` says the process lacked the privilege."""
    lowered = message.lower()
    return any(marker in lowered for marker in _PERMISSION_DENIED_MARKERS)


#: The station's own supplicant configuration: the first ``network={...}`` block is the one
#: the radio joins, so its SSID is the access point this station should be on.
SUPPLICANT_PATH = "/etc/wpa_supplicant/wpa_supplicant-halow0.conf"

#: One ``network={ ... }`` block. The block never nests, so the first ``}`` ends it.
_NETWORK_BLOCK_RE = re.compile(r"network\s*=\s*\{(.*?)\}", re.DOTALL)

#: A field line inside a block: ``ssid="orangepi4pro-halow0"`` or ``ssid=6f7261...``.
_SSID_FIELD_RE = re.compile(r"^[ \t]*ssid[ \t]*=[ \t]*(.+?)[ \t]*$", re.MULTILINE)


def ssid_from_supplicant(path: str = SUPPLICANT_PATH) -> str | None:
    """Return the SSID of the first ``network={...}`` block in a wpa_supplicant file.

    The expected access point is already written in the station's supplicant file, so it
    does not need to be written a second time as ``HALOW_EXPECTED_SSID``: the SSID is read
    from the file the radio actually joins. Never raises - a host with no supplicant (or one
    this process may not read) has no expected SSID, which is reported as "not configured".

    wpa_supplicant writes a printable SSID as ``ssid="name"`` with ``\\xNN``, ``\\\\`` and
    ``\\"`` escapes, and anything else as bare hex; both forms are decoded.
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    block = _NETWORK_BLOCK_RE.search(text)
    if block is None:
        return None
    field = _SSID_FIELD_RE.search(block.group(1))
    if field is None:
        return None
    return _decode_ssid(field.group(1))


def _decode_ssid(value: str) -> str | None:
    """Decode one ``ssid=`` value: quoted with escapes, or bare hex. ``None`` if unusable."""
    if not value.startswith('"'):
        try:
            return bytes.fromhex(value).decode("utf-8", "replace") or None
        except ValueError:
            return None
    end = value.rfind('"')
    if end <= 0:
        return None
    body = value[1:end]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            if following == "x" and index + 3 < len(body):
                try:
                    out.append(int(body[index + 2 : index + 4], 16))
                except ValueError:
                    return None
                index += 4
                continue
            if following in ("\\", '"', "'"):
                out.append(ord(following))
                index += 2
                continue
        out.extend(char.encode("utf-8"))
        index += 1
    return out.decode("utf-8", "replace") or None


#: The summary line iputils prints: ``rtt min/avg/max/mdev = 4.609/6.930/... ms``.
#: The average (second field) is the useful number.
_PING_SUMMARY_RE = re.compile(r"=\s*([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)\s*ms")

#: The packet-count summary: ``1 packets transmitted, 1 received, 0% packet loss``.
_PING_RECEIVED_RE = re.compile(r"(\d+)\s+(?:packets\s+)?received")


@dataclass
class HaLowLinkConfig:
    """Tunables for :class:`HaLowLinkService`."""

    interface: str | None = None
    #: The address the check probes over the radio: the access point (env
    #: ``HALOW_PEER_ADDR``; docs/halow-topology.md names it for each station). There is
    #: deliberately **no default**: probing an address nobody gave would
    #: report a healthy radio as broken, which the retired Pi Zero's
    #: 10.41.254.1 did. Unset, nothing is probed and the state is UNKNOWN with
    #: :data:`PEER_NOT_CONFIGURED`.
    peer_addr: str | None = None
    #: The address behind the access point that the second probe asks (env
    #: ``HALOW_BEYOND_ADDR``). Unset, it is the gateway of the interface's own
    #: default route, and without such a route nothing behind it is checked.
    beyond_addr: str | None = None
    #: The SSID this station should be associated with (env
    #: ``HALOW_EXPECTED_SSID``). Unset, the SSID is reported but not judged.
    expected_ssid: str | None = None
    #: The address this host holds on the HaLow subnet. There is deliberately
    #: **no default**: the address is board-specific, and adding a
    #: duplicate address to a shared /16 creates an ARP conflict while
    #: ``ip addr add`` still exits 0. A deployment sets it explicitly (env
    #: ``HALOW_LOCAL_ADDR``); with it unset, address re-application is
    #: disabled and the service only reports and recovers the association.
    local_addr: str | None = None
    check_interval_s: float = 10.0
    probe_timeout_s: float = 3.0
    #: ICMP echo packets sent per probe. More than one, because the link
    #: carries a ~16.5 % retry rate and a single lost echo is normal.
    probe_count: int = 3
    #: Consecutive failed probes before the link is declared DOWN, and rounds
    #: of silence behind an answering access point before it is DEGRADED.
    failure_threshold: int = 3
    #: Consecutive failed probes before recovery actions are attempted.
    recovery_threshold: int = 2
    #: Maximum recovery attempts within one outage. Past this the ladder
    #: stops and reports that a physical power cycle is required - a radio
    #: reload would wedge the card.
    max_restart_attempts: int = 3
    #: Seconds to wait between recovery attempts.
    recovery_backoff_s: float = 5.0
    #: Prefix length of the HaLow subnet. An address on the interface inside
    #: it (around the peer, or around the local address when no peer is
    #: configured) means the local address does not need re-applying.
    subnet_prefix: int = 16
    #: Interface address to re-apply when the radio restarted. Defaults to
    #: on only when a local address is configured; without one there is
    #: nothing to re-apply.
    reapply_address: bool | None = None
    #: systemctl unit that runs the supplicant for the HaLow interface.
    supplicant_unit: str | None = None
    #: Whether this process actuates recovery when the link is down.
    #:
    #: ``False`` (the default) means observe and report only. The address
    #: and the supplicant are owned by the privileged ``halow-link`` ladder,
    #: and the backend runs unprivileged (``User=pi``,
    #: ``NoNewPrivileges=true``) so it could not actuate the recovery
    #: anyway: ``ip addr add`` needs CAP_NET_ADMIN and restarting the
    #: supplicant needs a polkit grant. Two writers on the same mechanism
    #: also fight each other.
    enable_recovery: bool = False

    def unit_for(self, interface: str) -> str:
        """The systemd unit that supervises the supplicant for ``interface``."""
        if self.supplicant_unit:
            return self.supplicant_unit
        return f"wpa_supplicant@{interface}"

    def __post_init__(self) -> None:
        """Resolve the ``reapply_address`` tri-state.

        ``None`` means "follow the local address": re-apply it if one is
        configured, otherwise there is nothing to re-apply and the step is
        skipped. An explicit ``True`` still requires an address, because
        there is nothing to add without one.
        """
        if self.reapply_address is None:
            self.reapply_address = bool(self.local_addr)
        elif self.reapply_address and not self.local_addr:
            self.reapply_address = False


@dataclass
class _RecoveryOutcome:
    """What a recovery pass actually did.

    Kept separate from the log line so the outcome can be asserted in tests
    without matching on free text.
    """

    attempted: bool = False
    address_reapplied: bool = False
    supplicant_restarted: bool = False
    interface_restarted: bool = False
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Association:
    """What ``iw dev <iface> link`` says about the station's access point."""

    associated: bool
    bssid: str | None = None
    ssid: str | None = None


_NOT_ASSOCIATED = _Association(associated=False)


@dataclass(frozen=True)
class _Probe:
    """One probe of the peer over the HaLow interface."""

    reachable: bool
    rtt_ms: float | None = None
    error: str | None = None
    #: False when the probe could not run at all (no ``ping`` binary, no
    #: permission for its socket, a name that does not resolve). That is a
    #: fact about this host, so it is never read as a radio fault.
    ran: bool = True


class HaLowLinkService:
    """Watches the HaLow link and recovers it when it drops.

    All host interaction goes through injectable callables so the escalation
    logic is testable without a radio:

    Args:
        config: Tunables.
        run: Executes a command and returns its stdout. Defaults to a
            subprocess runner.
        driver_of: Returns the kernel driver bound to a network interface.
            Defaults to resolving the sysfs driver symlink.
        list_interfaces: Lists the candidate network interfaces. Defaults to
            reading ``/sys/class/net``.
        now: Clock, used for timestamps.
    """

    def __init__(
        self,
        config: HaLowLinkConfig | None = None,
        *,
        run: Callable[[list[str], float], tuple[int, str]] | None = None,
        driver_of: Callable[[str], str] | None = None,
        list_interfaces: Callable[[], list[str]] | None = None,
        now: Callable[[], _dt.datetime] | None = None,
    ) -> None:
        self.cfg = config or HaLowLinkConfig()
        self._run = run or _default_run
        self._driver_of = driver_of or _default_driver_of
        self._list_interfaces = list_interfaces or _default_list_interfaces
        self._now = now or (lambda: _dt.datetime.now(_dt.UTC))
        self.status = HaLowLinkStatus()
        self._task: asyncio.Task | None = None
        self._stopping = asyncio.Event()
        self._recovery_attempts = 0
        self._last_recovery_at: _dt.datetime | None = None

    async def _exec(self, cmd: list[str], timeout: float) -> tuple[int, str]:
        """Run a command without blocking the event loop.

        The probes are blocking subprocesses, and this service shares the
        event loop with the 20 Hz safety monitor and the 5 Hz telemetry
        websocket. A probe that stalled the loop for its timeout would
        starve the motor watchdog, so every command runs in a thread of this
        service's own: a radio that does not answer keeps nothing else waiting.
        """
        return await _PROBES.run(self._run, cmd, timeout)

    # ------------------------------ lifecycle ------------------------------

    async def start(self) -> None:
        """Start the monitoring loop. Safe to call twice."""
        if self._task is None or self._task.done():
            self._stopping.clear()
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        """Stop the monitoring loop."""
        self._stopping.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=self.cfg.check_interval_s * 2)
            except (TimeoutError, asyncio.CancelledError):
                pass
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                await self.check_once()
            except Exception:
                logger.exception("HaLow link check failed")
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=self.cfg.check_interval_s)
            except TimeoutError:
                continue

    # -------------------------------- checks --------------------------------

    async def check_once(self, recover: bool = True) -> HaLowLinkStatus:
        """Run one full check and update :attr:`status`.

        Args:
            recover: Whether a failed check may trigger recovery actions.
                Pass ``False`` for a read-only check - the API's manual
                "check now" endpoint uses it so that a caller polling the
                endpoint cannot restart the supplicant on the host.

        Returns the refreshed status.
        """
        iface = self.cfg.interface or await _PROBES.run(self._resolve_interface)
        now = self._now()

        if not iface:
            self._update(
                LinkState.UNKNOWN,
                now=now,
                peer_reachable=False,
                last_error="no HaLow interface found",
            )
            return self.status

        addresses = await self._read_addresses(iface)
        link = await self._read_association(iface)
        on_expected_ap = self._on_expected_ap(link)
        peer = self.cfg.peer_addr
        route_dev = await self._route_dev(peer) if peer else None
        # Nothing is probed without an association (the bound probe cannot
        # cross a radio that is not associated) or without a peer address.
        probe = await self._probe_peer(iface, peer) if link.associated and peer else None
        beyond_addr, beyond = None, None
        if probe is not None and probe.reachable:
            beyond_addr = await self._beyond_addr(iface)
            if beyond_addr:
                beyond = await self._probe_peer(iface, beyond_addr)
        beyond_failures = self._count_beyond(link, probe, beyond)

        # The route is never part of the verdict: with a second uplink to the
        # same LAN the routing table prefers it on a healthy radio. The probe
        # is bound to the HaLow interface, so its answer is the radio's.
        if not link.associated:
            observed = LinkState.DOWN
            error = "not associated"
        elif on_expected_ap is False:
            # On another access point the probe may well be answered (by a
            # path through that AP), so a wrong SSID is reported in
            # preference to the probe: it is the actionable fact.
            observed = LinkState.DEGRADED
            error = self._wrong_ap_error(link)
        elif probe is None:
            observed = LinkState.UNKNOWN
            error = PEER_NOT_CONFIGURED
        elif not probe.ran:
            observed = LinkState.UNKNOWN
            error = probe.error
        elif probe.reachable:
            observed = LinkState.UP
            error = None
        else:
            observed = LinkState.DEGRADED
            error = probe.error

        # UNKNOWN here means nothing about the radio could be measured: it is
        # not a failed check, so it neither counts towards DOWN nor recovers.
        measured = observed is not LinkState.UNKNOWN

        # Hysteresis: a single failed check must not declare the link down.
        # The HaLow link carries a ~16.5 % retry rate, so one lost probe is
        # ordinary, and declaring DOWN on it would push the service onto the
        # recovery ladder for a healthy link. Below the threshold the
        # previous state is held and the failure is only counted.
        if observed is LinkState.UP or not measured:
            failures = 0
        else:
            failures = self.status.consecutive_failures + 1

        if measured and observed is not LinkState.UP and failures < self.cfg.failure_threshold:
            state = self.status.state
            if state is LinkState.UP or state is LinkState.UNKNOWN:
                state = LinkState.DEGRADED
        else:
            state = observed

        self.status.consecutive_failures = failures

        # Beside the count above, never in it: that one starts the ladder.
        if observed is LinkState.UP and beyond_failures >= max(1, self.cfg.failure_threshold):
            state = LinkState.DEGRADED
            error = (
                "the access point answers, nothing behind it does "
                f"(no reply from {beyond_addr} in {beyond_failures} checks)"
            )

        self._update(
            state,
            now=now,
            interface=iface,
            addresses=addresses,
            link=link,
            on_expected_ap=on_expected_ap,
            peer_reachable=probe.reachable if probe else False,
            rtt_ms=probe.rtt_ms if probe else None,
            route_dev=route_dev,
            beyond_addr=beyond_addr,
            beyond_reachable=beyond.reachable if beyond and beyond.ran else None,
            beyond_failures=beyond_failures,
            last_error=error,
        )

        if observed is LinkState.UP or (not measured and link.associated):
            # A check with no fault of the station ends the outage the ladder was
            # working on: the access point answers, or the station is associated
            # again where nothing more can be measured. Without the second case a
            # host with no peer would never reset its attempts, and would stop
            # restarting the supplicant for good after three separate outages.
            self._recovery_attempts = 0
            self.status.reconnect_attempts = 0
        elif (
            recover
            and self.cfg.enable_recovery
            and failures >= max(self.cfg.recovery_threshold, self.cfg.failure_threshold)
        ):
            # Recovery may not run before the link has actually been
            # declared down - the down decision and the recovery trigger
            # share one threshold so the service cannot act on a link it
            # still considers healthy.
            #
            # It also may not run at all on a read-only check: the manual
            # "check now" endpoint is reachable from the LAN, and a caller
            # polling it must not be able to restart the supplicant.
            #
            # And it only runs when recovery is enabled at all. By default
            # this process observes and reports: the address and the
            # supplicant belong to the privileged halow-link ladder, and
            # this process is not privileged enough to actuate them anyway.
            outcome = await self._recover(iface)
            self._recovery_attempts += 1
            self.status.reconnect_attempts = self._recovery_attempts
            self.status.recovery_permitted = not any(
                _is_permission_denied(err) for err in outcome.errors
            )
            if outcome.errors:
                self.status.last_error = "; ".join(outcome.errors)
        elif recover and failures >= max(self.cfg.recovery_threshold, self.cfg.failure_threshold):
            # The link is down and recovery is not enabled here. Say so
            # plainly rather than letting it look like a link that was
            # offered a chance to recover and did not take it.
            #
            # ``recovery_permitted`` is False, not None: this process
            # demonstrably cannot actuate the ladder (it runs unprivileged,
            # so `ip addr add` needs CAP_NET_ADMIN and restarting the
            # supplicant needs a polkit grant), and None means "not yet
            # determined".
            self.status.recovery_permitted = False
            self.status.last_error = (error or "link down") + (
                " (recovery is not enabled in this process; the privileged "
                "link ladder owns the repair)"
            )

        return self.status

    def _update(
        self,
        state: LinkState,
        *,
        now: _dt.datetime,
        interface: str | None = None,
        addresses: list[str] | None = None,
        link: _Association = _NOT_ASSOCIATED,
        on_expected_ap: bool | None = None,
        peer_reachable: bool = False,
        rtt_ms: float | None = None,
        route_dev: str | None = None,
        beyond_addr: str | None = None,
        beyond_reachable: bool | None = None,
        beyond_failures: int = 0,
        last_error: str | None = None,
    ) -> None:
        previous = self.status.state
        self.status.state = state
        self.status.interface = interface if interface is not None else self.status.interface
        self.status.addresses = addresses or []
        self.status.associated = link.associated
        self.status.ssid = link.ssid
        self.status.bssid = link.bssid
        self.status.expected_ssid = self.cfg.expected_ssid
        self.status.on_expected_ap = on_expected_ap
        self.status.peer_reachable = peer_reachable
        self.status.rtt_ms = rtt_ms
        self.status.peer_addr = self.cfg.peer_addr
        self.status.route_dev = route_dev
        self.status.beyond_addr = beyond_addr
        self.status.beyond_reachable = beyond_reachable
        self.status.beyond_failures = beyond_failures
        self.status.last_error = last_error
        self.status.last_checked = now
        self.status.recovery_mode = "actuate" if self.cfg.enable_recovery else "observe"
        if previous != state:
            self.status.last_change = now
            logger.info(
                "HaLow link %s -> %s (interface=%s associated=%s ssid=%s peer_reachable=%s "
                "beyond_reachable=%s)",
                previous,
                state,
                self.status.interface,
                link.associated,
                link.ssid,
                peer_reachable,
                beyond_reachable,
            )

    # ------------------------------- probing -------------------------------

    def _resolve_interface(self) -> str | None:
        """Find the netdev bound to the HaLow driver.

        The interface name is not stable across radio restarts (the driver
        recreates it), so it is resolved by driver rather than by name.
        """
        try:
            entries = self._list_interfaces()
        except OSError:
            return None
        for name in sorted(entries):
            driver = self._driver_of(name)
            if driver and any(tag in driver for tag in HALOW_DRIVER_TAGS):
                return name
        return None

    async def _read_association(self, iface: str) -> _Association:
        """The station's access point, from ``iw dev <iface> link``.

        ``Not connected.`` and a failed command (the interface vanished) both
        read as not associated.
        """
        rc, out = await self._exec(["iw", "dev", iface, "link"], self.cfg.probe_timeout_s)
        if rc != 0:
            return _NOT_ASSOCIATED
        connected = _ASSOCIATED_RE.search(out)
        if not connected:
            return _NOT_ASSOCIATED
        ssid = _SSID_RE.search(out)
        return _Association(
            associated=True,
            bssid=connected.group(1),
            ssid=ssid.group(1) if ssid else None,
        )

    async def _read_addresses(self, iface: str) -> list[str]:
        """The IPv4 addresses on the interface; empty when they cannot be read."""
        rc, out = await self._exec(
            ["ip", "-4", "-o", "addr", "show", "dev", iface], self.cfg.probe_timeout_s
        )
        return [match.group(1) for match in _ADDR_RE.finditer(out)] if rc == 0 else []

    def _on_expected_ap(self, link: _Association) -> bool | None:
        """Whether the station is on the expected SSID; None when none is expected."""
        if self.cfg.expected_ssid is None:
            return None
        return link.associated and link.ssid == self.cfg.expected_ssid

    def _wrong_ap_error(self, link: _Association) -> str:
        on = f'"{link.ssid}"' if link.ssid is not None else "an access point with no SSID"
        return f'associated to {on} ({link.bssid}), not the expected "{self.cfg.expected_ssid}"'

    async def _route_dev(self, peer: str) -> str | None:
        """The interface the main routing table picks for ``peer``.

        Information only. A station with a second uplink to the same LAN
        routes ordinary traffic through it (the Pi 5's ``wlan0``, the Alta's
        USB Wi-Fi), while the probe is bound to the radio either way, so this
        never decides the state.
        """
        rc, out = await self._exec(["ip", "route", "get", peer], self.cfg.probe_timeout_s)
        if rc != 0:
            return None
        match = _ROUTE_DEV_RE.search(out)
        return match.group(1) if match else None

    async def _beyond_addr(self, iface: str) -> str | None:
        """What to ask behind the access point; None when nothing there is known.

        The default route of the HaLow interface itself, as
        ``scripts/halow_wifi_failover.sh`` reads it: the best default route of
        the host may be the Wi-Fi's. A gateway that is the access point is not
        behind it.
        """
        beyond = self.cfg.beyond_addr
        if beyond is None:
            rc, out = await self._exec(
                ["ip", "-4", "route", "show", "table", "main", "default", "dev", iface],
                self.cfg.probe_timeout_s,
            )
            gateway = _GATEWAY_RE.search(out) if rc == 0 else None
            beyond = gateway.group(1) if gateway else None
        return beyond if beyond != self.cfg.peer_addr else None

    def _count_beyond(self, link: _Association, probe: _Probe | None, beyond: _Probe | None) -> int:
        """Checks in a row in which the access point answered and nothing behind it did.

        A round in which the access point itself was silent says nothing about what lies
        behind it, so it neither counts nor clears the count; a lost association does.
        """
        if beyond is not None and beyond.ran:
            return 0 if beyond.reachable else self.status.beyond_failures + 1
        silent = link.associated and probe is not None and not probe.reachable
        return self.status.beyond_failures if silent else 0

    async def _probe_peer(self, iface: str, peer: str) -> _Probe:
        """Probe an address over the HaLow interface and measure the round trip.

        ``ping -I <iface>`` binds the socket to the radio's interface, so the
        echo leaves through the radio whatever the routing table prefers, and
        a reply can only have come back through it.

        Several packets are sent and **one reply is enough**. The HaLow link
        was measured with a ~16.5 % retry rate, so a single lost ICMP echo is
        normal and must not be read as an outage - reading it as one would
        make the service restart the supplicant on a healthy link.

        A probe that could not even be *run* (no ``ping`` binary, ``rc ==
        127``; or ping's own error exit, 2, such as no permission for its
        socket) is returned with ``ran=False``: it says nothing about the
        radio, so an unmeasurable link never triggers recovery.
        """
        count = max(1, int(self.cfg.probe_count))
        per_packet = max(1, int(self.cfg.probe_timeout_s))
        # Allow every packet its full timeout, plus a margin for start-up.
        budget = count * per_packet + 2.0
        rc, out = await self._exec(
            ["ping", "-I", iface, "-c", str(count), "-W", str(per_packet), peer],
            budget,
        )
        if rc == 127:
            return _Probe(False, error="ping is not available on this host", ran=False)

        # Either output form is accepted: the per-packet ``time=`` lines and
        # the ``rtt min/avg/max/mdev =`` summary. The summary's average is
        # preferred when both are present.
        summary = _PING_SUMMARY_RE.search(out)
        replies = _PING_REPLY_RE.findall(out)
        received = _PING_RECEIVED_RE.search(out)

        # ``0 received`` also matches the pattern, so the count must be
        # checked - a 100 % loss run would otherwise look like a success.
        got_replies = bool(replies) or bool(summary)
        if received is not None and int(received.group(1)) > 0:
            got_replies = True

        if not got_replies and rc == _PING_ERROR_EXIT:
            reason = _ping_error_line(out) or f"ping exited {rc}"
            if _is_permission_denied(reason):
                reason += (
                    " - ping needs CAP_NET_RAW (systemd/lawnberry-backend.service grants it "
                    "with AmbientCapabilities)"
                )
            return _Probe(False, error=f"probe could not run: {reason}", ran=False)
        if not got_replies:
            return _Probe(
                False, error=f"probe to {peer} over {iface} failed ({count} packets, no reply)"
            )
        if summary:
            return _Probe(True, rtt_ms=float(summary.group(2)))
        if replies:
            return _Probe(True, rtt_ms=float(replies[-1]))
        # A reply was counted but neither RTT form parsed.
        return _Probe(True)

    # ------------------------------- recovery ------------------------------

    async def _recover(self, iface: str) -> _RecoveryOutcome:
        """Run one recovery pass.

        The ladder is deliberately short, and stops where the repo's proven
        ladder stops:

        1. re-apply the HaLow-subnet address (lost on every radio restart),
        2. restart the supplicant (clears a stuck ``SSID-TEMP-DISABLED``).

        There is no third step. Reloading the radio wedges the card and only
        a physical power cycle clears it, so once the supplicant restart has
        been exhausted the service reports that a power cycle is needed and
        stops.
        """
        outcome = _RecoveryOutcome()
        now = self._now()
        last = self._last_recovery_at
        if last is not None:
            elapsed = (now - last).total_seconds()
            if elapsed < self.cfg.recovery_backoff_s:
                logger.debug(
                    "HaLow recovery backoff: %.1fs of %.1fs elapsed",
                    elapsed,
                    self.cfg.recovery_backoff_s,
                )
                return outcome

        outcome.attempted = True
        self._last_recovery_at = now

        if self.cfg.reapply_address:
            outcome.address_reapplied = await self._reapply_address(iface, outcome)

        if self._recovery_attempts < self.cfg.max_restart_attempts:
            outcome.supplicant_restarted = await self._restart_supplicant(iface, outcome)
        else:
            outcome.interface_restarted = await self._restart_interface(iface, outcome)

        if outcome.errors:
            logger.warning(
                "HaLow recovery attempt %s had errors: %s",
                self._recovery_attempts,
                "; ".join(outcome.errors),
            )
        else:
            logger.info(
                "HaLow recovery attempt %s: address=%s supplicant=%s",
                self._recovery_attempts,
                outcome.address_reapplied,
                outcome.supplicant_restarted,
            )
        return outcome

    async def _reapply_address(self, iface: str, outcome: _RecoveryOutcome) -> bool:
        """Re-add the HaLow-subnet address if it is missing.

        Does nothing when no address is configured: the address this host
        holds on the HaLow subnet is board-specific, and guessing one would
        put a duplicate address on a shared subnet.
        """
        if not self.cfg.local_addr:
            logger.debug("HaLow: no local address configured; skipping address re-application")
            return False
        rc, out = await self._exec(
            ["ip", "-4", "-o", "addr", "show", "dev", iface], self.cfg.probe_timeout_s
        )
        if rc != 0:
            outcome.errors.append(f"could not read addresses on {iface}")
            return False
        # The subnet is the peer's; with no peer configured, the local
        # address's own.
        anchor = self.cfg.peer_addr or self.cfg.local_addr.split("/", 1)[0]
        for match in _ADDR_RE.finditer(out):
            address = match.group(1)
            if _same_subnet(address, anchor, self.cfg.subnet_prefix):
                return False  # already present
        rc, _ = await self._exec(
            ["ip", "addr", "add", self.cfg.local_addr, "dev", iface],
            self.cfg.probe_timeout_s,
        )
        if rc != 0:
            outcome.errors.append(f"could not add {self.cfg.local_addr} to {iface}")
            return False
        logger.info("HaLow: re-applied %s on %s", self.cfg.local_addr, iface)
        return True

    async def _restart_supplicant(self, iface: str, outcome: _RecoveryOutcome) -> bool:
        unit = self.cfg.unit_for(iface)
        if not shutil.which("systemctl"):
            outcome.errors.append("systemctl unavailable; cannot restart supplicant")
            return False
        rc, out = await self._exec(
            ["systemctl", "restart", unit], self.cfg.recovery_backoff_s + 10.0
        )
        if rc != 0:
            outcome.errors.append(f"supplicant restart failed: {out.strip()[:200]}")
            return False
        logger.info("HaLow: restarted %s", unit)
        return True

    async def _restart_interface(self, iface: str, outcome: _RecoveryOutcome) -> bool:
        """Not used: there is no safe radio-level cycle.

        A ``ip link set down``/``up`` on the HaLow netdev is a driver-level
        reload of the MM6108 on this driver - it clears driver state and
        recreates the netdev - and the repo's hard rule is that a radio
        reload wedges the card and only a cold power cycle clears it. The
        same rule forbids ``rmmod``/``modprobe morse`` and a warm reboot.

        The ladder therefore stops at the supplicant restart. Past that point
        the only sanctioned recovery is the operator's physical power cycle,
        which this service reports rather than attempts.
        """
        outcome.errors.append(
            "supplicant restart exhausted; radio reload is unsafe (wedges the card) "
            "- a physical power cycle is required"
        )
        return False


def _ping_error_line(output: str) -> str:
    """The line of a failed ping run that says why: a permission line first."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if _is_permission_denied(line):
            return line
    return lines[0] if lines else ""


def _same_subnet(a: str, b: str, prefix: int) -> bool:
    """True when ``a`` and ``b`` share the first ``prefix`` bits."""
    try:
        pa = _ip_to_int(a)
        pb = _ip_to_int(b)
    except ValueError:
        return False
    if prefix <= 0:
        return True
    if prefix > 32:
        return False
    mask = (0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF
    return (pa & mask) == (pb & mask)


def _ip_to_int(addr: str) -> int:
    parts = addr.split(".")
    if len(parts) != 4:
        raise ValueError(f"not an IPv4 address: {addr}")
    value = 0
    for part in parts:
        octet = int(part)
        if not 0 <= octet <= 255:
            raise ValueError(f"not an IPv4 address: {addr}")
        value = (value << 8) | octet
    return value


def _default_run(cmd: list[str], timeout: float) -> tuple[int, str]:
    """Run ``cmd`` and return ``(returncode, stdout+stderr)``."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"{cmd[0]}: timed out after {timeout}s"
    except Exception as exc:  # noqa: BLE001 - a probe must never raise
        return 1, str(exc)
    return proc.returncode, f"{proc.stdout}{proc.stderr}"


def _default_driver_of(interface: str) -> str:
    """Return the kernel driver bound to ``interface``.

    ``/sys/class/net/<iface>/device/driver`` is a *symlink to the driver's
    directory*, so it cannot be read as a file - it has to be resolved and
    the basename taken.
    """
    link = f"/sys/class/net/{interface}/device/driver"
    try:
        return os.path.basename(os.path.realpath(link))
    except OSError:
        return ""


def _default_list_interfaces() -> list[str]:
    """List the network interfaces present on this host."""
    try:
        return sorted(os.listdir("/sys/class/net"))
    except OSError:
        return []


__all__ = [
    "HaLowLinkConfig",
    "HaLowLinkService",
    "LinkState",
    "HALOW_DRIVER_TAGS",
    "PEER_NOT_CONFIGURED",
    "SUPPLICANT_PATH",
    "ssid_from_supplicant",
]
