"""HaLow (S1G, 902-928 MHz) link status model.

The mower reaches the outside world over a HaLow radio, not Wi-Fi. The radio
is a slow, low-power link whose failure modes are silent: a station can be
*associated* to the AP while the path to the AP is broken, and the address
and routes can survive while nothing actually crosses the radio. Association
state alone is therefore not a health signal.

This model carries the link's observable state so the application layer can
act on it and the operator can see it.
"""

from __future__ import annotations

import datetime as _dt
from enum import StrEnum

from pydantic import BaseModel


class LinkState(StrEnum):
    """Health of the HaLow link as observed by the station.

    ``UNKNOWN`` is the state before the first probe completes, and the state
    on a host with no HaLow radio at all. It is deliberately *not* ``DOWN``:
    "we do not know" and "the link is broken" call for different responses.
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
        associated: Whether the station believes it is associated with an AP.
        peer_reachable: Whether the AP answered a probe over the radio.
        peer_addr: The AP address used for probing.
        rtt_ms: Round-trip time of the last successful probe, if any.
        consecutive_failures: Probes that have failed back to back.
        reconnect_attempts: Recovery attempts made since the link was last UP.
        last_error: The most recent failure reason, if any.
        last_change: When ``state`` last changed.
        last_checked: When the snapshot was last refreshed.
    """

    state: LinkState = LinkState.UNKNOWN
    interface: str | None = None
    associated: bool = False
    peer_reachable: bool = False
    peer_addr: str | None = None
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
        associated but the traffic is not actually crossing the radio -
        exactly the failure that looks healthy from one end and dead from
        the other. Only a link whose peer answered *over the radio* is
        usable.
        """
        return self.state is LinkState.UP and self.peer_reachable


__all__ = ["HaLowLinkStatus", "LinkState"]
