"""Application-layer recovery for the HaLow (S1G) radio link.

This is the layer the HaLow work in ``hardware/halow/alta-pi/README.md`` calls
missing: the link can drop without the host noticing, and nothing retries.

**Why association state is not enough.** A station can stay *associated* to
the AP while the path is broken, and the address and routes can survive a
radio restart. The symptom seen in the field was "the link drops and never
comes back" while the client was associated and happy, because traffic was
silently leaving via the house Wi-Fi instead of the radio. So the monitor
probes the AP **over the radio** and confirms the traffic is actually using
the HaLow interface.

**What it does.** Every check interval it:

1. resolves the HaLow interface (the one bound to a Morse Micro driver —
   ``morse_spi``, ``morse_sdio`` or the PCIe variant),
2. checks the station's association state,
3. confirms the route to the AP goes out the HaLow interface, not elsewhere,
4. probes the AP over that interface and measures the round-trip time.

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

from ..models.halow_link import HaLowLinkStatus, LinkState

logger = logging.getLogger(__name__)

# The kernel driver that binds a netdev to a HaLow (Morse Micro) radio.
#
# The name varies with the transport and the card: the Alta's SPI card binds
# to ``morse_spi``, an SDIO card to ``morse_sdio``, and a PCIe card to its
# own name. Matching one exact name would leave the service blind on the
# other cards, so every known spelling is matched instead.
HALOW_DRIVER_TAGS = ("morse", "mm6108")

#: `iw dev <iface> link` prints this when the station has an association.
_ASSOCIATED_RE = re.compile(r"^Connected to\s+([0-9a-fA-F:]{17})")

#: `ip route get <addr>` prints the outgoing device as `... dev <name> ...`.
_ROUTE_DEV_RE = re.compile(r"\bdev\s+(\S+)")

#: `ip -4 -o addr show dev <iface>` prints `inet <addr>/<len> scope ...`.
_ADDR_RE = re.compile(r"\binet\s+(\d+\.\d+\.\d+\.\d+)/(\d+)")

#: A single ICMP echo reply in iputils ping output: ``time=6.930 ms``.
_PING_REPLY_RE = re.compile(r"time=([0-9.]+)\s*ms")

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


#: The summary line iputils prints: ``rtt min/avg/max/mdev = 4.609/6.930/... ms``.
#: The average (second field) is the useful number.
_PING_SUMMARY_RE = re.compile(r"=\s*([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)\s*ms")

#: The packet-count summary: ``1 packets transmitted, 1 received, 0% packet loss``.
_PING_RECEIVED_RE = re.compile(r"(\d+)\s+(?:packets\s+)?received")

#: No default peer: the access point's address is deployment-specific, and the
#: retired ``10.41.254.1`` bridge must not be probed on a host that never
#: configures it. With no peer the link reports ``unknown`` and no probe runs.
DEFAULT_PEER_ADDR: str | None = None

#: Reported when ``HALOW_PEER_ADDR`` is unset.
PEER_NOT_CONFIGURED = "peer not configured (set HALOW_PEER_ADDR to the access point's address)"


@dataclass
class HaLowLinkConfig:
    """Tunables for :class:`HaLowLinkService`."""

    interface: str | None = None
    peer_addr: str | None = DEFAULT_PEER_ADDR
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
    #: Consecutive failed probes before the link is declared DOWN.
    failure_threshold: int = 3
    #: Consecutive failed probes before recovery actions are attempted.
    recovery_threshold: int = 2
    #: Maximum recovery attempts within one outage. Past this the ladder
    #: stops and reports that a physical power cycle is required - a radio
    #: reload would wedge the card.
    max_restart_attempts: int = 3
    #: Seconds to wait between recovery attempts.
    recovery_backoff_s: float = 5.0
    #: Units of the HaLow subnet (the AP's bridge is 10.41.254.1/16).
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
        starve the motor watchdog, so every command runs in a worker thread.
        """
        return await asyncio.to_thread(self._run, cmd, timeout)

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
        iface = self.cfg.interface or self._resolve_interface()
        now = self._now()

        if not iface:
            self._update(
                LinkState.UNKNOWN,
                now=now,
                associated=False,
                peer_reachable=False,
                last_error="no HaLow interface found",
            )
            return self.status

        associated = await self._is_associated(iface)
        if not self.cfg.peer_addr:
            # Nothing to probe: the peer is deployment-specific. Report the
            # missing configuration instead of running `ip route get None`.
            self._update(
                LinkState.UNKNOWN,
                now=now,
                associated=associated,
                peer_reachable=False,
                last_error=PEER_NOT_CONFIGURED,
            )
            return self.status
        route_ok, route_dev = await self._route_uses_interface(iface)
        reachable, rtt_ms, probe_error = await self._probe_peer()

        # The link is only UP when the AP answered *and* the traffic is
        # actually crossing the radio. An association with traffic on the
        # wrong path is the exact failure this service exists to catch.
        #
        # When the route is wrong, that is reported in preference to the
        # probe failure: the probe failing is a *consequence* of the traffic
        # taking the wrong path, and the wrong path is the actionable fact.
        if reachable and route_ok:
            observed = LinkState.UP
            error = None
        elif not route_ok:
            observed = LinkState.DEGRADED if associated else LinkState.DOWN
            error = f"peer traffic not using {iface} (route dev={route_dev})"
        elif associated:
            observed = LinkState.DEGRADED
            error = probe_error
        else:
            observed = LinkState.DOWN
            error = probe_error or "not associated"

        # Hysteresis: a single failed check must not declare the link down.
        # The HaLow link carries a ~16.5 % retry rate, so one lost probe is
        # ordinary, and declaring DOWN on it would push the service onto the
        # recovery ladder for a healthy link. Below the threshold the
        # previous state is held and the failure is only counted.
        if observed is LinkState.UP:
            failures = 0
        else:
            failures = self.status.consecutive_failures + 1

        if observed is not LinkState.UP and failures < self.cfg.failure_threshold:
            state = self.status.state
            if state is LinkState.UP or state is LinkState.UNKNOWN:
                state = LinkState.DEGRADED
        else:
            state = observed

        self.status.consecutive_failures = failures

        self._update(
            state,
            now=now,
            interface=iface,
            associated=associated,
            peer_reachable=reachable,
            rtt_ms=rtt_ms,
            last_error=error,
        )

        if state is LinkState.UP:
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
        associated: bool = False,
        peer_reachable: bool = False,
        rtt_ms: float | None = None,
        last_error: str | None = None,
    ) -> None:
        previous = self.status.state
        self.status.state = state
        self.status.interface = interface if interface is not None else self.status.interface
        self.status.associated = associated
        self.status.peer_reachable = peer_reachable
        self.status.rtt_ms = rtt_ms
        self.status.peer_addr = self.cfg.peer_addr
        self.status.last_error = last_error
        self.status.last_checked = now
        self.status.recovery_mode = "actuate" if self.cfg.enable_recovery else "observe"
        if previous != state:
            self.status.last_change = now
            logger.info(
                "HaLow link %s -> %s (interface=%s associated=%s peer_reachable=%s)",
                previous,
                state,
                self.status.interface,
                associated,
                peer_reachable,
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

    async def _is_associated(self, iface: str) -> bool:
        rc, out = await self._exec(["iw", "dev", iface, "link"], self.cfg.probe_timeout_s)
        if rc != 0:
            return False
        return bool(_ASSOCIATED_RE.search(out))

    async def _route_uses_interface(self, iface: str) -> tuple[bool, str | None]:
        """Check that traffic to the peer would leave via the HaLow interface.

        Returns ``(ok, device)``. When the route points at another device the
        traffic is leaving the radio - the silent-failure mode.
        """
        rc, out = await self._exec(
            ["ip", "route", "get", self.cfg.peer_addr], self.cfg.probe_timeout_s
        )
        if rc != 0:
            return False, None
        match = _ROUTE_DEV_RE.search(out)
        if not match:
            return False, None
        return match.group(1) == iface, match.group(1)

    async def _probe_peer(self) -> tuple[bool, float | None, str | None]:
        """Probe the AP over the radio and measure the round-trip time.

        Several packets are sent and **one reply is enough**. The HaLow link
        was measured with a ~16.5 % retry rate, so a single lost ICMP echo is
        normal and must not be read as an outage - reading it as one would
        make the service restart the supplicant on a healthy link.

        The return value is ``(reachable, rtt_ms, error)``. A probe that
        could not even be *run* (no ``ping`` binary, for example) reports
        ``rc == 127`` and is reported as a probe error rather than a link
        fault, so an unreachable measurement never triggers recovery.
        """
        count = max(1, int(self.cfg.probe_count))
        per_packet = max(1, int(self.cfg.probe_timeout_s))
        # Allow every packet its full timeout, plus a margin for start-up.
        budget = count * per_packet + 2.0
        rc, out = await self._exec(
            ["ping", "-c", str(count), "-W", str(per_packet), self.cfg.peer_addr],
            budget,
        )
        if rc == 127:
            return False, None, "ping is not available on this host"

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

        if not got_replies:
            return False, None, f"probe to {self.cfg.peer_addr} failed ({count} packets, no reply)"
        if summary:
            return True, float(summary.group(2)), None
        if replies:
            return True, float(replies[-1]), None
        # A reply was counted but neither RTT form parsed.
        return True, None, None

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
        for match in _ADDR_RE.finditer(out):
            address = match.group(1)
            if _same_subnet(address, self.cfg.peer_addr, self.cfg.subnet_prefix):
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


def _same_subnet(a: str | None, b: str | None, prefix: int) -> bool:
    """True when ``a`` and ``b`` share the first ``prefix`` bits."""
    if not a or not b:
        return False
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
    "DEFAULT_PEER_ADDR",
    "PEER_NOT_CONFIGURED",
    "HALOW_DRIVER_TAGS",
]
