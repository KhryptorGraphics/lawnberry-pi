"""Tests for the HaLow application-layer link recovery.

These cover the failure modes that actually bit in the field, not the
wiring:

* a station that is *associated* but whose traffic has silently left the
  radio (the "drops and never comes back" symptom),
* the HaLow-subnet address being lost on every radio restart,
* a supplicant that is alive but stuck,
* the escalation stopping before anything unsafe is attempted,
* a host with no HaLow radio at all.
"""

from __future__ import annotations

import pytest

from backend.src.models.halow_link import LinkState
from backend.src.services.halow_link_service import (
    HaLowLinkConfig,
    HaLowLinkService,
    _same_subnet,
)

ASSOCIATED_OUTPUT = """Connected to a8:dd:9f:4d:c6:17 (on wlan0)
\tSSID: giggahalow
\tfreq: 5520
\tRX: 2861348 bytes (26234 packets)
\tTX: 7692 bytes (88 packets)
"""

ROUTE_VIA_HALOW = "10.41.254.1 dev wlan0 src 10.41.254.2 uid 1000 \n    cache \n"

ROUTE_VIA_BACKHAUL = "10.41.254.1 via 192.168.1.1 dev wlx3c330000831e src 192.168.1.184 uid 1000 \n"

PING_OK = """PING 10.41.254.1 (10.41.254.1) 56(84) bytes of data.
64 bytes from 10.41.254.1: icmp_seq=1 ttl=64 time=6.93 ms

--- 10.41.254.1 ping statistics ---
1 packets transmitted, 1 received, 0% packet loss, time 0ms
rtt min/avg/max/mdev = 6.930/6.930/6.930/0.000 ms
"""

# The exact output the Alta produced for a healthy 2-packet probe.
PING_OK_MULTI = """PING 10.41.254.1 (10.41.254.1) 56(84) bytes of data.
64 bytes from 10.41.254.1: icmp_seq=1 ttl=64 time=4.609 ms
64 bytes from 10.41.254.1: icmp_seq=2 ttl=64 time=9.252 ms

--- 10.41.254.1 ping statistics ---
2 packets transmitted, 2 received, 0% packet loss, time 1001ms
rtt min/avg/max/mdev = 4.609/6.930/9.252/2.321 ms
"""

PING_FAIL = """PING 10.41.254.1 (10.41.254.1) 56(84) bytes of data.

--- 10.41.254.1 ping statistics ---
1 packets transmitted, 0 received, 100% packet loss, time 0ms
"""

# The exact output the Alta produced when the link had really dropped:
# one packet lost outright, one answered with "Destination Host Unreachable".
PING_FAIL_MULTI = """PING 10.41.254.1 (10.41.254.1) 56(84) bytes of data.
From 10.41.254.2 icmp_seq=1 Destination Host Unreachable

--- 10.41.254.1 ping statistics ---
2 packets transmitted, 0 received, +1 errors, 100% packet loss, time 1001ms
"""

ADDR_WITH_HALOW = (
    "4: wlan0    inet 10.41.254.2/16 scope global wlan0\\       valid_lft forever\n"
    "4: wlan0    inet 192.168.1.184/24 metric 700 brd 192.168.1.255 scope global dynamic wlan0\n"
)

ADDR_WITHOUT_HALOW = (
    "4: wlan0    inet 192.168.1.184/24 metric 700 brd 192.168.1.255 scope global dynamic wlan0\n"
)


#: The address the tests configure for the station. Deliberately NOT the
#: Alta's 10.41.254.2 - the service must never carry a board-specific
#: address by default, so the tests set one explicitly and assert against
#: that explicit value.
TEST_LOCAL_ADDR = "10.41.7.9/16"


class FakeHost:
    """Records the commands the service runs and replays canned output."""

    def __init__(
        self,
        *,
        associated: bool = True,
        route_via_halow: bool = True,
        ping_ok: bool = True,
        addr_has_halow: bool = True,
        driver: str = "morse_spi",
        interfaces: list[str] | None = None,
        halow_interface: str = "wlan0",
        ping_output: str | None = None,
    ) -> None:
        self.associated = associated
        self.route_via_halow = route_via_halow
        self.ping_ok = ping_ok
        self.addr_has_halow = addr_has_halow
        self.driver = driver
        self.halow_interface = halow_interface
        self.interfaces = interfaces if interfaces is not None else ["eth0", "wlan0"]
        self.ping_output = ping_output
        self.commands: list[list[str]] = []

    def run(self, cmd: list[str], timeout: float) -> tuple[int, str]:
        self.commands.append(cmd)
        joined = " ".join(cmd)
        if joined.startswith("iw dev"):
            if not self.associated:
                return 1, "command failed: No such device\n"
            return 0, ASSOCIATED_OUTPUT
        if joined.startswith("ip route get"):
            if self.route_via_halow:
                return 0, ROUTE_VIA_HALOW
            return 0, ROUTE_VIA_BACKHAUL
        if joined.startswith("ip -4 -o addr show"):
            if self.addr_has_halow:
                return 0, ADDR_WITH_HALOW
            return 0, ADDR_WITHOUT_HALOW
        if joined.startswith("ip addr add"):
            return 0, ""
        if joined.startswith("ping"):
            if self.ping_output is not None:
                return (0 if "received" in self.ping_output else 1), self.ping_output
            if self.ping_ok:
                return 0, PING_OK
            return 1, PING_FAIL
        if joined.startswith("systemctl restart"):
            return 0, ""
        return 1, f"unhandled command: {joined}"

    def driver_of(self, interface: str) -> str:
        # Only the interface named by ``driver`` is bound to the HaLow radio.
        if interface == self.halow_interface:
            return self.driver
        return "other_driver"

    def list_interfaces(self) -> list[str]:
        return list(self.interfaces)

    def ran(self, prefix: str) -> bool:
        return any(" ".join(cmd).startswith(prefix) for cmd in self.commands)


def make_service(host: FakeHost, **cfg_kwargs) -> HaLowLinkService:
    defaults = {
        "peer_addr": "10.41.254.1",
        "check_interval_s": 0.05,
        "probe_timeout_s": 0.05,
        "recovery_threshold": 1,
        "failure_threshold": 1,
        "recovery_backoff_s": 0.0,
        # The ladder tests exercise the ladder; the observe-mode default is
        # covered by its own test.
        "enable_recovery": True,
        "local_addr": TEST_LOCAL_ADDR,
    }
    defaults.update(cfg_kwargs)
    config = HaLowLinkConfig(**defaults)
    return HaLowLinkService(
        config,
        run=host.run,
        driver_of=host.driver_of,
        list_interfaces=host.list_interfaces,
    )


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------


def test_resolves_interface_by_driver_not_by_name():
    """The interface is found via the morse driver, so a renamed radio works."""
    host = FakeHost(driver="morse_spi")
    service = make_service(host)
    assert service._resolve_interface() == "wlan0"


@pytest.mark.parametrize(
    "driver",
    ["morse_spi", "morse_sdio", "morse_pci", "mm6108_sdio", "mm6108_pci"],
)
def test_resolves_interface_for_every_known_card_driver(driver):
    """Each transport names its driver differently; all must be found.

    The mower's card is a PCIe WM6108, the AP's is SDIO and the Alta's is
    SPI, so a service that only matched one of them would be blind on the
    others.
    """
    host = FakeHost(driver=driver)
    service = make_service(host)
    assert service._resolve_interface() == "wlan0"


def test_does_not_match_a_non_halow_driver():
    host = FakeHost(driver="mt7601u")
    service = make_service(host)
    assert service._resolve_interface() is None


def test_reports_unknown_when_no_halow_radio_present():
    """A host without the radio must not be reported as broken."""
    host = FakeHost(driver="mt7601u", halow_interface="nonexistent")
    service = make_service(host)
    assert service._resolve_interface() is None


@pytest.mark.asyncio
async def test_unset_peer_reports_unknown_without_probing():
    host = FakeHost()
    service = make_service(host, peer_addr=None)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.UNKNOWN
    assert status.peer_reachable is False
    assert "peer not configured" in (status.last_error or "")
    assert not host.ran("ip route get")
    assert not host.ran("ping")


@pytest.mark.asyncio
async def test_check_without_radio_reports_unknown():
    host = FakeHost(driver="mt7601u", halow_interface="nonexistent")
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UNKNOWN
    assert status.peer_reachable is False
    assert "no HaLow interface" in (status.last_error or "")


# --------------------------------------------------------------------------
# Healthy link
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_healthy_link_is_up_with_rtt():
    host = FakeHost()
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.associated is True
    assert status.peer_reachable is True
    assert status.rtt_ms == pytest.approx(6.93)
    assert status.interface == "wlan0"
    assert status.consecutive_failures == 0


@pytest.mark.asyncio
async def test_healthy_link_triggers_no_recovery():
    host = FakeHost()
    service = make_service(host)
    await service.check_once()
    assert not host.ran("ip addr add")
    assert not host.ran("systemctl restart")


# --------------------------------------------------------------------------
# The silent failure: associated, but traffic is not on the radio
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_associated_but_traffic_off_radio_is_degraded_not_up():
    """The field failure: associated and happy, but the path is broken.

    This must not be reported as UP - that is the whole point of the
    service - and it must not be reported as DOWN either, because the
    radio itself is fine.
    """
    host = FakeHost(associated=True, route_via_halow=False, ping_ok=False)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.DEGRADED
    assert status.associated is True
    assert status.peer_reachable is False


@pytest.mark.asyncio
async def test_off_radio_route_is_reported_in_the_error():
    host = FakeHost(route_via_halow=False, ping_ok=False)
    service = make_service(host)
    status = await service.check_once()
    assert status.last_error is not None
    assert "wlan0" in status.last_error


# --------------------------------------------------------------------------
# Down link and recovery ladder
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_disassociated_link_is_down():
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.DOWN
    assert status.associated is False


@pytest.mark.asyncio
async def test_recovery_reapplies_the_lost_halow_address():
    """The address is lost on every radio restart and must be re-added."""
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=False)
    service = make_service(host)
    await service.check_once()
    assert host.ran("ip addr add")
    assert any(TEST_LOCAL_ADDR in " ".join(cmd) for cmd in host.commands), (
        "the configured HaLow-subnet address must be re-applied"
    )


@pytest.mark.asyncio
async def test_recovery_does_not_reapply_an_address_that_is_present():
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=True)
    service = make_service(host)
    await service.check_once()
    assert not host.ran("ip addr add")


@pytest.mark.asyncio
async def test_recovery_restarts_the_supplicant():
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host)
    await service.check_once()
    assert host.ran("systemctl restart")
    restarts = [c for c in host.commands if c[:2] == ["systemctl", "restart"]]
    assert restarts[0][2] == "wpa_supplicant@wlan0"


@pytest.mark.asyncio
async def test_recovery_never_cycles_the_radio_interface():
    """A radio reload wedges the card; the ladder must stop before it."""
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host)
    for _ in range(10):
        await service.check_once()
    for cmd in host.commands:
        joined = " ".join(cmd)
        assert "link set" not in joined
        assert "modprobe" not in joined
        assert "rmmod" not in joined


@pytest.mark.asyncio
async def test_recovery_stops_after_the_restart_budget_and_asks_for_a_power_cycle():
    """Past the budget the service must report, not escalate to anything unsafe."""
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, max_restart_attempts=2)
    for _ in range(5):
        await service.check_once()
    status = service.status
    assert status.reconnect_attempts >= 2
    assert "power cycle" in (status.last_error or "")


@pytest.mark.asyncio
async def test_recovery_counter_resets_once_the_link_returns():
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host)
    await service.check_once()
    assert service.status.reconnect_attempts > 0

    host.associated = True
    host.ping_ok = True
    host.route_via_halow = True
    await service.check_once()
    assert service.status.reconnect_attempts == 0
    assert service.status.state is LinkState.UP


# --------------------------------------------------------------------------
# Probe parsing - the output formats the real boards actually produce
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_reads_rtt_from_the_summary_line():
    """iputils prints the average in the ``rtt min/avg/max/mdev`` summary."""
    host = FakeHost(ping_output=PING_OK_MULTI)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.rtt_ms == pytest.approx(6.930)


@pytest.mark.asyncio
async def test_probe_reads_rtt_from_the_per_packet_line():
    host = FakeHost(ping_output=PING_OK)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.rtt_ms == pytest.approx(6.930)


@pytest.mark.asyncio
async def test_probe_with_zero_received_is_not_reachable():
    """``0 received`` must not be mistaken for a reply."""
    host = FakeHost(ping_output=PING_FAIL_MULTI)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is not LinkState.UP
    assert status.peer_reachable is False


@pytest.mark.asyncio
async def test_probe_sends_more_than_one_packet():
    """One lost echo is normal on this link, so the probe must tolerate it."""
    host = FakeHost()
    service = make_service(host)
    await service.check_once()
    pings = [c for c in host.commands if c[0] == "ping"]
    assert pings
    count = int(pings[0][pings[0].index("-c") + 1])
    assert count >= 2


@pytest.mark.asyncio
async def test_a_single_failed_check_does_not_declare_the_link_down():
    """Hysteresis: one lost probe must not push the link onto the ladder."""
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, failure_threshold=3, recovery_threshold=3)
    await service.check_once()
    assert service.status.state is not LinkState.DOWN
    assert not host.ran("systemctl restart")


@pytest.mark.asyncio
async def test_repeated_failures_eventually_declare_the_link_down():
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, failure_threshold=3, recovery_threshold=3)
    for _ in range(3):
        await service.check_once()
    assert service.status.state is LinkState.DOWN


@pytest.mark.asyncio
async def test_a_read_only_check_never_restarts_the_supplicant():
    """A manual check from the API must not be able to restart anything.

    The endpoint is reachable from the LAN, so a caller polling it must not
    be able to restart the supplicant on the host.
    """
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=False)
    service = make_service(host)
    status = await service.check_once(recover=False)
    assert status.state is not LinkState.UP
    assert not host.ran("systemctl restart")
    assert not host.ran("ip addr add")


@pytest.mark.asyncio
async def test_is_usable_requires_the_peer_to_have_answered_over_the_radio():
    """DEGRADED is the associated-but-path-broken state - not usable."""
    host = FakeHost(associated=True, route_via_halow=False, ping_ok=False)
    service = make_service(host)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DEGRADED
    assert status.associated is True
    assert status.peer_reachable is False
    assert status.is_usable is False


@pytest.mark.asyncio
async def test_is_usable_is_true_for_a_healthy_link():
    host = FakeHost()
    service = make_service(host)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.UP
    assert status.is_usable is True


@pytest.mark.asyncio
async def test_observe_mode_issues_no_privileged_command():
    """The default is observe-and-report: nothing privileged is attempted.

    The backend runs unprivileged (``User=pi``, ``NoNewPrivileges=true``),
    so ``ip addr add`` would fail with EPERM and the supplicant restart
    would need a polkit grant. The address and the supplicant belong to the
    privileged halow-link ladder anyway - two writers on the same mechanism
    fight each other.
    """
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=False)
    service = make_service(host, enable_recovery=False)
    status = await service.check_once()
    assert status.state is not LinkState.UP
    assert not host.ran("ip addr add")
    assert not host.ran("systemctl restart")
    assert status.recovery_mode == "observe"


@pytest.mark.asyncio
async def test_observe_mode_says_recovery_is_not_enabled():
    """A downed link must not look like it was offered a chance to recover."""
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, enable_recovery=False)
    status = await service.check_once()
    assert "recovery is not enabled" in (status.last_error or "")


@pytest.mark.asyncio
async def test_actuate_mode_is_reported_as_such():
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, enable_recovery=True)
    status = await service.check_once()
    assert status.recovery_mode == "actuate"


@pytest.mark.asyncio
async def test_permission_denied_is_distinguished_from_a_failed_recovery():
    """EPERM must read as "not allowed to try", not "tried and failed"."""
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=False)

    def run(cmd: list[str], timeout: float) -> tuple[int, str]:
        joined = " ".join(cmd)
        if joined.startswith("ip addr add"):
            return 255, "RTNETLINK answers: Operation not permitted"
        if joined.startswith("systemctl restart"):
            return 1, (
                "Failed to restart wpa_supplicant@wlan0.service: "
                "Interactive authentication required."
            )
        return host.run(cmd, timeout)

    service = HaLowLinkService(
        HaLowLinkConfig(
            peer_addr="10.41.254.1",
            check_interval_s=0.05,
            probe_timeout_s=0.05,
            recovery_threshold=1,
            failure_threshold=1,
            recovery_backoff_s=0.0,
            enable_recovery=True,
            local_addr=TEST_LOCAL_ADDR,
        ),
        run=run,
        driver_of=host.driver_of,
        list_interfaces=host.list_interfaces,
    )
    status = await service.check_once()
    assert status.recovery_permitted is False
    assert "could not add" in (status.last_error or "")


@pytest.mark.asyncio
async def test_recovery_is_permitted_when_the_commands_succeed():
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=False)
    service = make_service(host, enable_recovery=True)
    status = await service.check_once()
    assert status.recovery_permitted is True


@pytest.mark.asyncio
async def test_a_read_only_check_does_not_overwrite_last_error():
    """A read-only check must leave the error text alone.

    The manual "check now" endpoint is read-only, so it must not append the
    ownership note to a link error the operator is trying to read.
    """
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, enable_recovery=False)
    await service.check_once(recover=False)
    plain = service.status.last_error
    assert plain is not None
    assert "recovery is not enabled" not in plain

    # A writable check does add the note, and the read-only one must not
    # replace it either.
    await service.check_once()
    assert "recovery is not enabled" in (service.status.last_error or "")
    await service.check_once(recover=False)
    assert "recovery is not enabled" not in (service.status.last_error or "")


@pytest.mark.asyncio
async def test_observe_mode_marks_the_ladder_as_not_permitted():
    """None means "not yet determined"; this process cannot actuate."""
    host = FakeHost(associated=False, ping_ok=False)
    service = make_service(host, enable_recovery=False)
    await service.check_once()
    assert service.status.recovery_permitted is False


@pytest.mark.asyncio
async def test_a_generic_recovery_failure_does_not_mark_the_ladder_inert():
    """A command that failed for a non-permission reason is not a privilege
    problem - the ladder was allowed to try."""
    host = FakeHost(associated=False, ping_ok=False, addr_has_halow=False)

    def run(cmd: list[str], timeout: float) -> tuple[int, str]:
        if " ".join(cmd).startswith("ip addr add"):
            return 2, "RTNETLINK answers: Cannot assign requested address"
        return host.run(cmd, timeout)

    service = HaLowLinkService(
        HaLowLinkConfig(
            peer_addr="10.41.254.1",
            check_interval_s=0.05,
            probe_timeout_s=0.05,
            recovery_threshold=1,
            failure_threshold=1,
            recovery_backoff_s=0.0,
            enable_recovery=True,
            local_addr=TEST_LOCAL_ADDR,
        ),
        run=run,
        driver_of=host.driver_of,
        list_interfaces=host.list_interfaces,
    )
    status = await service.check_once()
    assert status.recovery_permitted is True


@pytest.mark.asyncio
async def test_missing_ping_binary_is_reported_as_a_probe_error():
    """A host with no ping must not have its link declared broken."""
    host = FakeHost()

    def run(cmd: list[str], timeout: float) -> tuple[int, str]:
        if cmd[0] == "ping":
            return 127, "/bin/sh: ping: not found"
        return host.run(cmd, timeout)

    service = HaLowLinkService(
        HaLowLinkConfig(
            peer_addr="10.41.254.1",
            check_interval_s=0.05,
            probe_timeout_s=0.05,
            recovery_threshold=1,
        ),
        run=run,
        driver_of=host.driver_of,
        list_interfaces=host.list_interfaces,
    )
    status = await service.check_once()
    assert status.peer_reachable is False
    assert "ping is not available" in (status.last_error or "")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def test_same_subnet_matches_the_halow_subnet():
    assert _same_subnet("10.41.254.2", "10.41.254.1", 16)
    assert not _same_subnet("192.168.1.184", "10.41.254.1", 16)


def test_same_subnet_handles_a_different_prefix():
    assert _same_subnet("10.41.254.2", "10.41.0.1", 16)
    assert not _same_subnet("10.41.254.2", "10.42.0.1", 16)
    assert _same_subnet("10.41.7.2", "10.41.7.1", 24)


def test_same_subnet_rejects_garbage():
    assert not _same_subnet("not-an-ip", "10.41.254.1", 16)
    assert not _same_subnet("10.41.254.999", "10.41.254.1", 16)


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_and_stop_run_the_loop():
    import asyncio

    host = FakeHost()
    service = make_service(host)
    await service.start()
    await asyncio.sleep(0.12)
    await service.stop()
    assert host.ran("ping")


@pytest.mark.asyncio
async def test_stop_is_safe_when_never_started():
    host = FakeHost()
    service = make_service(host)
    await service.stop()
