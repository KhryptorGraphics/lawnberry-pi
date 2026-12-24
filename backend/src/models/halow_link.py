"""HaLow (S1G, 902-928 MHz) link status model.

The mower reaches the outside world over a HaLow radio, not Wi-Fi. The radio
is a slow, low-power link whose failure modes are silent: a station can be
*associated* to the AP while nothing crosses the radio, and the address and
routes can survive a radio that has stopped passing traffic. Association
state alone is therefore not a health signal: the link is judged by a probe
that is bound to the HaLow interface, so its answer can only have crossed the
radio.

This model carries the link's observable state so the application layer can
act on it and the operator can see it.
"""

from __future__ import annotations

import datetime as _dt
from enum import StrEnum

from pydantic import BaseModel


class LinkState(StrEnum):
    """Health of the HaLow link as observed by the station.

    ``UNKNOWN`` is the state before the first probe completes, on a host with
    no HaLow radio at all, and whenever the radio could not be measured (no
    peer address is configured, or the probe itself could not run). It is
    deliberately *not* ``DOWN``: "we do not know" and "the link is broken"
    call for different responses.
    """

    UP = "up"
    DEGRADED = "degraded"
    DOWN = "down"
    UNKNOWN = "unknown"


class HaLowLinkStatus(BaseModel):
    """Snapshot of the HaLow link.

    Attributes:
        state: Coarse health of the link.
        interface: The HaLow network interface the status was read from.
        addresses: The IPv4 addresses that interface holds now. The station's
            address is a DHCP lease that changes, so this is where another
            board reads it; empty when it holds none.
        associated: Whether the station believes it is associated with an AP.
        ssid: SSID of the access point the station is associated with
            (``iw dev <iface> link``); None when not associated.
        bssid: BSSID (radio MAC address) of that access point; None when not
            associated.
        expected_ssid: The access point this station should be on
            (``HALOW_EXPECTED_SSID``); None when not configured.
        on_expected_ap: Whether the station is associated with the expected
            SSID. None when no SSID is expected, or nothing was measured.
        peer_reachable: Whether the peer answered the probe bound to the HaLow
            interface, i.e. over the radio.
        peer_addr: The address probed (``HALOW_PEER_ADDR``); None when not
            configured, in which case nothing is probed.
        route_dev: Information only: the interface the main routing table
            picks for ``peer_addr``. A station with a second uplink to the
            same LAN (the Pi 5's and the Alta's Wi-Fi) routes ordinary
            traffic there; the probe is bound to the radio either way.
        beyond_addr: The address behind the access point that was asked: the
            gateway of the HaLow interface's default route, or
            ``HALOW_BEYOND_ADDR``; None when there is none, or the access point
            did not answer.
        beyond_reachable: Whether it answered over the radio; None when it was
            not checked.
        beyond_failures: Checks in a row in which the access point answered
            and ``beyond_addr`` did not. Not a failure of this station.
        rtt_ms: Round-trip time of the last successful probe, if any.
        consecutive_failures: Probes that have failed back to back.
        reconnect_attempts: Recovery attempts made since the link last checked
            without a fault.
        last_error: The most recent failure reason, if any.
        last_change: When ``state`` last changed.
        last_checked: When the snapshot was last refreshed.
    """

    state: LinkState = LinkState.UNKNOWN
    interface: str | None = None
    addresses: list[str] = []
    associated: bool = False
    ssid: str | None = None
    bssid: str | None = None
    expected_ssid: str | None = None
    on_expected_ap: bool | None = None
    peer_reachable: bool = False
    peer_addr: str | None = None
    route_dev: str | None = None
    beyond_addr: str | None = None
    beyond_reachable: bool | None = None
    beyond_failures: int = 0
    rtt_ms: float | None = None
    consecutive_failures: int = 0
    reconnect_attempts: int = 0
    last_error: str | None = None
    last_change: _dt.datetime | None = None
    last_checked: _dt.datetime | None = None
    #: Whether this process is actually allowed to perform recovery.
    #:
    #: ``None`` means "not yet determined" - no recovery has been attempted.
    #: ``False`` means the ladder is **inert**: the process lacks the
    #: privileges it needs (``ip addr add`` needs CAP_NET_ADMIN, and
    #: restarting the supplicant needs a polkit grant). The backend runs as
    #: ``User=pi`` with ``NoNewPrivileges=true``, so under the shipped unit
    #: this is ``False`` and recovery must be delegated to a privileged
    #: helper. Reporting it is the difference between "the link did not
    #: recover" and "this process was never allowed to try".
    recovery_permitted: bool | None = None
    #: How this process handles a downed link.
    #:
    #: ``observe`` (the default) - report the state and change nothing. The
    #: address and the supplicant are already owned by the privileged
    #: ``halow-link`` ladder, and two writers on the same mechanism fight
    #: each other. The backend also runs unprivileged
    #: (``User=pi``, ``NoNewPrivileges=true``), so it could not actuate the
    #: recovery even if it wanted to: ``ip addr add`` needs CAP_NET_ADMIN
    #: and restarting the supplicant needs a polkit grant.
    #:
    #: ``actuate`` - attempt the recovery ladder in-process. Only useful
    #: where the process is actually privileged for it.
    recovery_mode: str = "observe"

    @property
    def is_usable(self) -> bool:
        """True when the link can carry traffic right now.

        ``DEGRADED`` does **not** count: it is the state where the station is
        associated but the probe over the radio went unanswered, the
        station is on an access point other than the expected one, or nothing
        behind the access point answers - the failures that look healthy from
        one end and dead from the other.
        Only a link whose peer answered *over the radio* is usable.
        """
        return self.state is LinkState.UP and self.peer_reachable


__all__ = ["HaLowLinkStatus", "LinkState"]
