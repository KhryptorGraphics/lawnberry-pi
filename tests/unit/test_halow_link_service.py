"""Tests for the HaLow application-layer link monitor and its recovery ladder.

The command output the service parses is real output recorded on the boards
(``tests/fixtures/halow/``; ``tests/unit/_halow_recordings.py`` names the board,
the command and the exit status of each). The tests cover the failure modes
that actually bit in the field, not the wiring:

* both stations also reach the house LAN over Wi-Fi, so the routing table names
  the Wi-Fi for the access point while the radio is healthy: the probe is bound
  to the HaLow interface and the route is reported as information only
  (docs/halow-topology.md),
* a station associated to another access point than the expected one,
* an access point that answers while nothing behind it does: not the station's fault,
* a probe that cannot run on the host (no CAP_NET_RAW, no peer configured) is
  not a radio fault,
* the HaLow-subnet address being lost on every radio restart,
* a supplicant that is alive but stuck,
* the escalation stopping before anything unsafe is attempted,
* a host with no HaLow radio at all.
"""

from __future__ import annotations

import asyncio

import pytest

from backend.src.models.halow_link import LinkState
from backend.src.services.halow_link_service import (
    PEER_NOT_CONFIGURED,
    HaLowLinkConfig,
    HaLowLinkService,
    _same_subnet,
    ssid_from_supplicant,
)
from tests.unit._halow_recordings import (
    ADDR_ALTA,
    ADDR_PI5,
    AP,
    AP_BSSID,
    AP_SSID,
    IW_ALTA,
    IW_NO_DEVICE,
    IW_PI5,
    IW_PI5_PI_ZERO,
    PING_ALTA,
    PING_NO_CAP,
    PING_NO_REPLY,
    PING_PI5,
    ROUTE_ALTA,
    ROUTE_PI5,
    ROUTE_PI5_UNANSWERED,
    ROUTER,
    UNANSWERED,
    RecordedHost,
    Recording,
)

# Probe outputs in the two forms iputils prints, kept from the earlier
# topology for the parser tests (the address is irrelevant to the parser).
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

# The exact output the Alta produced when the link had really dropped:
# one packet lost outright, one answered with "Destination Host Unreachable".
PING_FAIL_MULTI = """PING 10.41.254.1 (10.41.254.1) 56(84) bytes of data.
From 10.41.254.2 icmp_seq=1 Destination Host Unreachable

--- 10.41.254.1 ping statistics ---
2 packets transmitted, 0 received, +1 errors, 100% packet loss, time 1001ms
"""

#: The address the tests configure for the station. Deliberately NOT a
#: board's real address - the service must never carry a board-specific
#: address by default, so the tests set one explicitly and assert against
#: that explicit value.
TEST_LOCAL_ADDR = "10.41.7.9/16"


def make_service(host: RecordedHost, **cfg_kwargs) -> HaLowLinkService:
    defaults = {
        "peer_addr": AP,
        "check_interval_s": 0.05,
        # 3 s per packet, so the probe is exactly the recorded command; the
        # replay does not wait for it.
        "probe_timeout_s": 3.0,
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
    host = RecordedHost(driver="morse_spi")
    service = make_service(host)
    assert service._resolve_interface() == "halow0"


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
    host = RecordedHost(driver=driver)
    service = make_service(host)
    assert service._resolve_interface() == "halow0"


def test_does_not_match_a_non_halow_driver():
    host = RecordedHost(driver="mt7601u")
    service = make_service(host)
    assert service._resolve_interface() is None


def test_reports_unknown_when_no_halow_radio_present():
    """A host without the radio must not be reported as broken."""
    host = RecordedHost(driver="mt7601u", halow_interface="nonexistent")
    service = make_service(host)
    assert service._resolve_interface() is None


@pytest.mark.asyncio
async def test_check_without_radio_reports_unknown():
    host = RecordedHost(driver="mt7601u", halow_interface="nonexistent")
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UNKNOWN
    assert status.peer_reachable is False
    assert "no HaLow interface" in (status.last_error or "")
    assert (status.ssid, status.on_expected_ap, status.route_dev) == (None, None, None)
    assert host.commands == []


# --------------------------------------------------------------------------
# The rule: the probe is bound to the radio; the route is information
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_pi5_today_is_up_although_its_route_to_the_ap_is_its_wifi():
    """The Pi 5 on 2026-12-07: radio fine, routing table pointing at wlan0.

    The old rule called this DEGRADED ("peer traffic not using halow0 (route
    dev=wlan0)") while the bound probe answered in 4-15 ms. With a second
    uplink to the same LAN the route says which uplink carries ordinary
    traffic, not whether the radio works.
    """
    host = RecordedHost(iw=IW_PI5, route=ROUTE_PI5, ping=PING_PI5)
    service = make_service(host, expected_ssid=AP_SSID)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert (status.interface, status.associated, status.peer_reachable) == ("halow0", True, True)
    assert (status.ssid, status.bssid) == (AP_SSID, AP_BSSID)
    assert (status.expected_ssid, status.on_expected_ap) == (AP_SSID, True)
    assert status.route_dev == "wlan0"
    assert status.peer_addr == AP
    assert status.rtt_ms == pytest.approx(8.096)
    assert status.last_error is None
    assert status.consecutive_failures == 0
    assert status.is_usable is True


@pytest.mark.asyncio
async def test_the_alta_is_judged_the_same_way():
    """The Alta routes the AP through its USB Wi-Fi too; its radio answered."""
    host = RecordedHost(iw=IW_ALTA, route=ROUTE_ALTA, ping=PING_ALTA)
    service = make_service(host, expected_ssid=AP_SSID)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert (status.ssid, status.bssid, status.on_expected_ap) == (AP_SSID, AP_BSSID, True)
    assert status.route_dev == "wlx3c330000831e"
    assert status.rtt_ms == pytest.approx(23.107)


@pytest.mark.asyncio
async def test_the_station_reports_the_address_it_holds_now():
    """Its lease changes; the Alta's panel reads it here instead of keeping a copy."""
    host = RecordedHost(addr=ADDR_ALTA)
    service = make_service(host)
    assert (await service.check_once()).addresses == ["192.168.1.93"]
    host.addr = Recording("alta-ip-addr-halow0.txt", 1)  # the interface is gone
    assert (await service.check_once()).addresses == []


@pytest.mark.asyncio
async def test_the_probe_is_bound_to_the_halow_interface():
    """`ping -I <iface>`: the echo leaves through the radio whatever the routes say."""
    host = RecordedHost()
    service = make_service(host)
    await service.check_once()
    assert host.pings() == [["ping", "-I", "halow0", "-c", "3", "-W", "3", AP]]


@pytest.mark.asyncio
async def test_the_route_is_reported_and_never_becomes_the_error():
    host = RecordedHost(route=ROUTE_PI5_UNANSWERED, ping=PING_NO_REPLY)
    service = make_service(host, peer_addr=UNANSWERED)
    status = await service.check_once()
    assert status.route_dev == "wlan0"
    assert status.last_error is not None
    assert "route" not in status.last_error and "wlan0" not in status.last_error


@pytest.mark.asyncio
async def test_a_bound_probe_without_a_reply_is_degraded_while_associated():
    """Associated, but nothing answered over the radio: the silent failure."""
    host = RecordedHost(route=ROUTE_PI5_UNANSWERED, ping=PING_NO_REPLY)
    service = make_service(host, peer_addr=UNANSWERED, failure_threshold=3)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DEGRADED
    assert (status.associated, status.peer_reachable, status.rtt_ms) == (True, False, None)
    assert status.last_error == "probe to 192.0.2.1 over halow0 failed (3 packets, no reply)"
    assert status.consecutive_failures == 1


@pytest.mark.asyncio
async def test_associated_to_another_ap_than_the_expected_one_is_degraded():
    """The Pi 5's recorded association to the retired Pi Zero AP.

    The probe is still reported (another AP may well pass traffic), but the
    station is not where it should be, and that is the error shown.
    """
    host = RecordedHost(iw=IW_PI5_PI_ZERO, ping=PING_PI5)
    service = make_service(host, expected_ssid=AP_SSID, failure_threshold=3)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DEGRADED
    assert (status.ssid, status.bssid) == ("giggahalow", "a8:dd:9f:4d:c6:17")
    assert status.on_expected_ap is False
    assert status.peer_reachable is True
    assert status.last_error == (
        'associated to "giggahalow" (a8:dd:9f:4d:c6:17), not the expected "orangepi4pro-halow0"'
    )
    assert status.is_usable is False


@pytest.mark.asyncio
async def test_without_an_expected_ssid_the_ssid_is_reported_but_not_judged():
    host = RecordedHost(iw=IW_PI5_PI_ZERO, ping=PING_PI5)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.ssid == "giggahalow"
    assert (status.expected_ssid, status.on_expected_ap) == (None, None)


@pytest.mark.asyncio
async def test_without_a_peer_nothing_is_probed_and_the_state_is_unknown():
    """No made-up address is probed: the monitor says the peer is not configured."""
    host = RecordedHost()
    service = make_service(host, peer_addr=None, expected_ssid=AP_SSID)
    status = await service.check_once()
    assert status.state is LinkState.UNKNOWN
    assert status.last_error == PEER_NOT_CONFIGURED
    assert status.last_error.startswith("peer not configured")
    assert (status.associated, status.ssid, status.on_expected_ap) == (True, AP_SSID, True)
    assert (status.peer_addr, status.peer_reachable, status.route_dev) == (None, False, None)
    assert not host.ran("ping") and not host.ran("ip route get")
    # Not a failed check: nothing counts towards DOWN and nothing recovers.
    assert status.consecutive_failures == 0
    assert not host.ran("systemctl restart")


@pytest.mark.asyncio
async def test_a_wrong_ap_is_reported_even_without_a_peer():
    host = RecordedHost(iw=IW_PI5_PI_ZERO)
    service = make_service(host, peer_addr=None, expected_ssid=AP_SSID, failure_threshold=3)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DEGRADED
    assert status.on_expected_ap is False
    assert "not the expected" in (status.last_error or "")


@pytest.mark.asyncio
async def test_a_probe_without_cap_net_raw_is_unknown_and_never_recovers():
    """The Pi 5's hand-installed backend unit lacks the CAP_NET_RAW grant.

    ping then cannot open its socket and exits 2: that is a fact about the
    host, not the radio, so it must neither degrade the link nor make the
    ladder restart the supplicant, even with recovery enabled.
    """
    host = RecordedHost(ping=PING_NO_CAP)
    service = make_service(host, enable_recovery=True)
    for _ in range(4):
        status = await service.check_once()
    assert status.state is LinkState.UNKNOWN
    assert status.associated is True and status.peer_reachable is False
    assert status.last_error is not None
    assert status.last_error.startswith(
        "probe could not run: ping: socket: Operation not permitted"
    )
    assert "CAP_NET_RAW" in status.last_error
    assert status.consecutive_failures == 0
    assert not host.ran("systemctl restart") and not host.ran("ip addr add")


@pytest.mark.asyncio
async def test_not_connected_is_down_and_nothing_is_probed():
    host = RecordedHost(associated=False)
    service = make_service(host, expected_ssid=AP_SSID)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DOWN
    assert (status.associated, status.ssid, status.bssid) == (False, None, None)
    assert status.on_expected_ap is False
    assert status.last_error == "not associated"
    assert host.pings() == []
    assert status.route_dev == "wlan0"  # still reported


@pytest.mark.asyncio
async def test_a_vanished_interface_reads_as_not_associated():
    """`iw` on a missing interface exits 237 ("No such device")."""
    host = RecordedHost(iw=IW_NO_DEVICE)
    service = make_service(host)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DOWN
    assert status.associated is False
    assert host.pings() == []


# --------------------------------------------------------------------------
# Healthy link
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_healthy_link_is_up_with_rtt():
    host = RecordedHost()
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.associated is True
    assert status.peer_reachable is True
    assert status.rtt_ms == pytest.approx(8.096)
    assert status.interface == "halow0"
    assert status.consecutive_failures == 0


@pytest.mark.asyncio
async def test_healthy_link_triggers_no_recovery():
    host = RecordedHost()
    service = make_service(host)
    await service.check_once()
    assert not host.ran("ip addr add")
    assert not host.ran("systemctl restart")


# --------------------------------------------------------------------------
# Down link and recovery ladder
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_disassociated_link_is_down():
    host = RecordedHost(associated=False)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.DOWN
    assert status.associated is False


@pytest.mark.asyncio
async def test_recovery_reapplies_the_lost_halow_address():
    """The address is lost on every radio restart and must be re-added.

    The Alta's recorded addresses hold only its LAN lease, so the configured
    10.41/16 address is missing. No peer is configured, so the subnet is the
    local address's own.
    """
    host = RecordedHost(associated=False, addr=ADDR_ALTA)
    service = make_service(host, peer_addr=None)
    await service.check_once()
    assert host.ran("ip addr add")
    assert any(TEST_LOCAL_ADDR in " ".join(cmd) for cmd in host.commands), (
        "the configured HaLow-subnet address must be re-applied"
    )


@pytest.mark.asyncio
async def test_recovery_does_not_reapply_an_address_that_is_present():
    """The Pi 5's recorded addresses include 10.41.254.3/16: already on the subnet."""
    host = RecordedHost(associated=False, addr=ADDR_PI5)
    service = make_service(host, peer_addr=None)
    await service.check_once()
    assert not host.ran("ip addr add")


@pytest.mark.asyncio
async def test_with_a_peer_the_address_check_uses_the_peers_subnet():
    """The Alta's 192.168.1.93/24 is inside the AP's 192.168/16: nothing to add."""
    host = RecordedHost(associated=False, addr=ADDR_ALTA)
    service = make_service(host, peer_addr=AP)
    await service.check_once()
    assert not host.ran("ip addr add")


@pytest.mark.asyncio
async def test_recovery_restarts_the_supplicant():
    host = RecordedHost(associated=False)
    service = make_service(host)
    await service.check_once()
    assert host.ran("systemctl restart")
    restarts = [c for c in host.commands if c[:2] == ["systemctl", "restart"]]
    assert restarts[0][2] == "wpa_supplicant@halow0"


@pytest.mark.asyncio
async def test_recovery_never_cycles_the_radio_interface():
    """A radio reload wedges the card; the ladder must stop before it."""
    host = RecordedHost(associated=False)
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
    host = RecordedHost(associated=False)
    service = make_service(host, max_restart_attempts=2)
    for _ in range(5):
        await service.check_once()
    status = service.status
    assert status.reconnect_attempts >= 2
    assert "power cycle" in (status.last_error or "")


@pytest.mark.asyncio
async def test_recovery_counter_resets_once_the_link_returns():
    host = RecordedHost(associated=False)
    service = make_service(host)
    await service.check_once()
    assert service.status.reconnect_attempts > 0

    host.associated = True
    await service.check_once()
    assert service.status.reconnect_attempts == 0
    assert service.status.state is LinkState.UP


@pytest.mark.asyncio
async def test_an_association_that_returns_without_a_peer_ends_the_outage_count():
    """Without a peer the link can never read UP; association returning must
    still reset the attempts, or the ladder would stop after three outages."""
    host = RecordedHost(associated=False)
    service = make_service(host, peer_addr=None)
    await service.check_once()
    assert service.status.reconnect_attempts == 1

    host.associated = True
    status = await service.check_once()
    assert status.state is LinkState.UNKNOWN
    assert status.reconnect_attempts == 0
    assert service._recovery_attempts == 0


# --------------------------------------------------------------------------
# Probe parsing - the output formats the real boards actually produce
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_reads_rtt_from_the_summary_line():
    """iputils prints the average in the ``rtt min/avg/max/mdev`` summary."""
    host = RecordedHost(ping_output=PING_OK_MULTI)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.rtt_ms == pytest.approx(6.930)


@pytest.mark.asyncio
async def test_probe_reads_rtt_from_the_per_packet_line():
    host = RecordedHost(ping_output=PING_OK)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is LinkState.UP
    assert status.rtt_ms == pytest.approx(6.930)


@pytest.mark.asyncio
async def test_probe_with_zero_received_is_not_reachable():
    """``0 received`` must not be mistaken for a reply."""
    host = RecordedHost(ping_output=PING_FAIL_MULTI)
    service = make_service(host)
    status = await service.check_once()
    assert status.state is not LinkState.UP
    assert status.peer_reachable is False


@pytest.mark.asyncio
async def test_probe_sends_more_than_one_packet():
    """One lost echo is normal on this link, so the probe must tolerate it."""
    host = RecordedHost()
    service = make_service(host)
    await service.check_once()
    pings = host.pings()
    assert pings
    count = int(pings[0][pings[0].index("-c") + 1])
    assert count >= 2


@pytest.mark.asyncio
async def test_a_single_failed_check_does_not_declare_the_link_down():
    """Hysteresis: one lost probe must not push the link onto the ladder."""
    host = RecordedHost(associated=False)
    service = make_service(host, failure_threshold=3, recovery_threshold=3)
    await service.check_once()
    assert service.status.state is not LinkState.DOWN
    assert not host.ran("systemctl restart")


@pytest.mark.asyncio
async def test_repeated_failures_eventually_declare_the_link_down():
    host = RecordedHost(associated=False)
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
    host = RecordedHost(associated=False, addr=ADDR_ALTA)
    service = make_service(host, peer_addr=None)
    status = await service.check_once(recover=False)
    assert status.state is not LinkState.UP
    assert not host.ran("systemctl restart")
    assert not host.ran("ip addr add")


@pytest.mark.asyncio
async def test_is_usable_requires_the_peer_to_have_answered_over_the_radio():
    """DEGRADED is the associated-but-unanswered state - not usable."""
    host = RecordedHost(route=ROUTE_PI5_UNANSWERED, ping=PING_NO_REPLY)
    service = make_service(host, peer_addr=UNANSWERED)
    status = await service.check_once(recover=False)
    assert status.state is LinkState.DEGRADED
    assert status.associated is True
    assert status.peer_reachable is False
    assert status.is_usable is False


@pytest.mark.asyncio
async def test_is_usable_is_true_for_a_healthy_link():
    host = RecordedHost()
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
    host = RecordedHost(associated=False, addr=ADDR_ALTA)
    service = make_service(host, enable_recovery=False, peer_addr=None)
    status = await service.check_once()
    assert status.state is not LinkState.UP
    assert not host.ran("ip addr add")
    assert not host.ran("systemctl restart")
    assert status.recovery_mode == "observe"


@pytest.mark.asyncio
async def test_observe_mode_says_recovery_is_not_enabled():
    """A downed link must not look like it was offered a chance to recover."""
    host = RecordedHost(associated=False)
    service = make_service(host, enable_recovery=False)
    status = await service.check_once()
    assert "recovery is not enabled" in (status.last_error or "")


@pytest.mark.asyncio
async def test_actuate_mode_is_reported_as_such():
    host = RecordedHost(associated=False)
    service = make_service(host, enable_recovery=True)
    status = await service.check_once()
    assert status.recovery_mode == "actuate"


@pytest.mark.asyncio
async def test_permission_denied_is_distinguished_from_a_failed_recovery():
    """EPERM must read as "not allowed to try", not "tried and failed"."""
    host = RecordedHost(associated=False, addr=ADDR_ALTA)

    def run(cmd: list[str], timeout: float) -> tuple[int, str]:
        joined = " ".join(cmd)
        if joined.startswith("ip addr add"):
            return 255, "RTNETLINK answers: Operation not permitted"
        if joined.startswith("systemctl restart"):
            return 1, (
                "Failed to restart wpa_supplicant@halow0.service: "
                "Interactive authentication required."
            )
        return host.run(cmd, timeout)

    service = HaLowLinkService(
        HaLowLinkConfig(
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
    host = RecordedHost(associated=False, addr=ADDR_ALTA)
    service = make_service(host, enable_recovery=True, peer_addr=None)
    status = await service.check_once()
    assert status.recovery_permitted is True


@pytest.mark.asyncio
async def test_a_read_only_check_does_not_overwrite_last_error():
    """A read-only check must leave the error text alone.

    The manual "check now" endpoint is read-only, so it must not append the
    ownership note to a link error the operator is trying to read.
    """
    host = RecordedHost(associated=False)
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
    host = RecordedHost(associated=False)
    service = make_service(host, enable_recovery=False)
    await service.check_once()
    assert service.status.recovery_permitted is False


@pytest.mark.asyncio
async def test_a_generic_recovery_failure_does_not_mark_the_ladder_inert():
    """A command that failed for a non-permission reason is not a privilege
    problem - the ladder was allowed to try."""
    host = RecordedHost(associated=False, addr=ADDR_ALTA)

    def run(cmd: list[str], timeout: float) -> tuple[int, str]:
        if " ".join(cmd).startswith("ip addr add"):
            return 2, "RTNETLINK answers: Cannot assign requested address"
        return host.run(cmd, timeout)

    service = HaLowLinkService(
        HaLowLinkConfig(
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
async def test_missing_ping_binary_is_unknown_not_a_link_fault():
    """A host with no ping must not have its link declared broken."""
    host = RecordedHost()

    def run(cmd: list[str], timeout: float) -> tuple[int, str]:
        if cmd[0] == "ping":
            return 127, "/bin/sh: ping: not found"
        return host.run(cmd, timeout)

    service = HaLowLinkService(
        HaLowLinkConfig(
            peer_addr=AP,
            check_interval_s=0.05,
            probe_timeout_s=0.05,
            recovery_threshold=1,
            enable_recovery=True,
        ),
        run=run,
        driver_of=host.driver_of,
        list_interfaces=host.list_interfaces,
    )
    status = await service.check_once()
    assert status.state is LinkState.UNKNOWN
    assert status.peer_reachable is False
    assert "ping is not available" in (status.last_error or "")
    assert not host.ran("systemctl restart")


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
# Beyond the access point
# --------------------------------------------------------------------------

DEFAULT_ROUTE = f"default via {ROUTER} proto dhcp src 192.168.1.245 metric 700 \n"


async def _checks(service: HaLowLinkService, n: int, **kwargs):
    for _ in range(n):
        status = await service.check_once(**kwargs)
    return status


@pytest.mark.asyncio
async def test_an_access_point_that_answers_with_nothing_behind_it_is_degraded():
    """2026-12-23: both boards were cut off behind their access points and the link read up."""
    host = RecordedHost(default_route=DEFAULT_ROUTE, beyond=PING_NO_REPLY)
    service = make_service(host, failure_threshold=3, expected_ssid=AP_SSID)
    status = await _checks(service, 2)
    assert (status.state, status.beyond_failures) == (LinkState.UP, 2), "one lost round is ordinary"
    status = await _checks(service, 1)
    assert status.state is LinkState.DEGRADED and status.is_usable is False
    assert (status.peer_reachable, status.beyond_addr, status.beyond_reachable) == (
        True,
        ROUTER,
        False,
    )
    assert "the access point answers, nothing behind it does" in status.last_error
    assert ROUTER in status.last_error
    host.beyond = PING_PI5
    status = await _checks(service, 1)
    assert (status.state, status.last_error, status.beyond_failures) == (LinkState.UP, None, 0)
    assert status.beyond_reachable is True and status.is_usable is True


@pytest.mark.asyncio
async def test_what_lies_behind_the_access_point_never_starts_the_ladder():
    """Restarting this station does not help, and it is no failure of its own."""
    host = RecordedHost(default_route=DEFAULT_ROUTE, beyond=PING_NO_REPLY)
    service = make_service(host, failure_threshold=1, recovery_threshold=1, enable_recovery=True)
    status = await _checks(service, 10)
    assert status.state is LinkState.DEGRADED
    assert (status.consecutive_failures, status.reconnect_attempts) == (0, 0)
    assert status.recovery_permitted is None
    assert not host.ran("systemctl") and not host.ran("ip addr add")
    # A real fault of the radio still starts it, at its own count.
    host.ping = PING_NO_REPLY
    status = await _checks(service, 1)
    assert status.consecutive_failures == 1 and host.ran("systemctl restart")


@pytest.mark.asyncio
async def test_observe_mode_does_not_speak_of_a_repair_for_it():
    host = RecordedHost(default_route=DEFAULT_ROUTE, beyond=PING_NO_REPLY)
    status = await _checks(make_service(host, enable_recovery=False), 5)
    assert "recovery is not enabled" not in status.last_error
    assert status.recovery_permitted is None


@pytest.mark.asyncio
async def test_a_router_that_ignores_a_ping_now_and_then_changes_nothing():
    host = RecordedHost(default_route=DEFAULT_ROUTE)
    service = make_service(host, failure_threshold=3)
    for missed in (True, False, True, True, False, True, True, False):
        host.beyond = PING_NO_REPLY if missed else PING_PI5
        status = await service.check_once()
        assert status.state is LinkState.UP and status.is_usable is True
        assert status.last_error is None and status.beyond_reachable is not missed


@pytest.mark.asyncio
async def test_without_a_default_route_nothing_behind_it_is_checked():
    host = RecordedHost(default_route="", beyond=PING_NO_REPLY)
    status = await _checks(make_service(host, failure_threshold=1), 5)
    assert status.state is LinkState.UP and status.is_usable is True
    assert (status.beyond_addr, status.beyond_reachable, status.beyond_failures) == (None, None, 0)
    assert [cmd[-1] for cmd in host.pings()] == [AP] * 5


@pytest.mark.asyncio
async def test_a_gateway_that_is_the_access_point_itself_is_nothing_behind_it():
    host = RecordedHost(default_route=f"default via {AP} proto dhcp metric 700 \n")
    status = await make_service(host).check_once()
    assert (status.beyond_addr, status.beyond_reachable) == (None, None)
    assert len(host.pings()) == 1


@pytest.mark.asyncio
async def test_a_silent_access_point_costs_no_second_probe():
    """The check gets no longer, and what lies behind is not judged by a radio that is mute."""
    host = RecordedHost(default_route=DEFAULT_ROUTE, ping=PING_NO_REPLY, beyond=PING_NO_REPLY)
    service = make_service(host, failure_threshold=3)
    status = await _checks(service, 2, recover=False)
    assert [cmd[-1] for cmd in host.pings()] == [AP, AP]
    assert (status.beyond_reachable, status.beyond_failures) == (None, 0)
    assert status.last_error.startswith(f"probe to {AP} over halow0 failed")
    host.associated = False
    await _checks(service, 1, recover=False)
    assert len(host.pings()) == 2


@pytest.mark.asyncio
async def test_the_second_probe_is_bound_to_the_radio_too_and_its_address_can_be_given():
    """Without the binding the Wi-Fi would answer for the radio."""
    host = RecordedHost(default_route=DEFAULT_ROUTE)
    await make_service(host).check_once()
    assert host.pings()[1] == ["ping", "-I", "halow0", "-c", "3", "-W", "3", ROUTER]
    host = RecordedHost(default_route=DEFAULT_ROUTE)
    status = await make_service(host, beyond_addr="192.168.1.64").check_once()
    assert host.pings()[1][-1] == status.beyond_addr == "192.168.1.64"
    assert not host.ran("ip -4 route show")


@pytest.mark.asyncio
async def test_a_second_probe_that_cannot_run_is_no_silence_behind_the_access_point():
    host = RecordedHost(default_route=DEFAULT_ROUTE, beyond=PING_NO_CAP)
    status = await _checks(make_service(host, failure_threshold=1), 3)
    assert status.state is LinkState.UP
    assert (status.beyond_reachable, status.beyond_failures) == (None, 0)


@pytest.mark.asyncio
async def test_the_wrong_access_point_stays_the_reason_when_nothing_is_behind_it_either():
    host = RecordedHost(iw=IW_PI5_PI_ZERO, default_route=DEFAULT_ROUTE, beyond=PING_NO_REPLY)
    service = make_service(host, expected_ssid=AP_SSID, failure_threshold=3)
    status = await _checks(service, 4, recover=False)
    assert status.state is LinkState.DEGRADED and "not the expected" in status.last_error


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_and_stop_run_the_loop():
    host = RecordedHost()
    service = make_service(host)
    await service.start()
    await asyncio.sleep(0.12)
    await service.stop()
    assert host.ran("ping")


@pytest.mark.asyncio
async def test_stop_is_safe_when_never_started():
    host = RecordedHost()
    service = make_service(host)
    await service.stop()


# --------------------------------------------------------------------------
# The expected SSID, derived from the station's own supplicant file
# --------------------------------------------------------------------------
def _supplicant(tmp_path, body: str) -> str:
    file = tmp_path / "wpa_supplicant-halow0.conf"
    file.write_text(body, encoding="utf-8")
    return str(file)


def test_ssid_is_read_from_the_first_network_block(tmp_path):
    """The block the radio joins names the expected access point; a second block does not."""
    path = _supplicant(
        tmp_path,
        "ctrl_interface=/var/run/wpa_supplicant\n"
        "\n"
        "network={\n"
        '\tssid="orangepi4pro-halow0"\n'
        "\tkey_mgmt=SAE\n"
        '\tpsk="secret"\n'
        "}\n"
        "\n"
        "network={\n"
        '\tssid="giggahalow"\n'
        "}\n",
    )
    assert ssid_from_supplicant(path) == "orangepi4pro-halow0"


def test_ssid_decodes_the_hex_form(tmp_path):
    """wpa_supplicant writes a name it cannot quote as bare hex."""
    path = _supplicant(tmp_path, "network={\n\tssid=6f72616e676570693470726f2d68616c6f7730\n}\n")
    assert ssid_from_supplicant(path) == "orangepi4pro-halow0"


def test_ssid_decodes_the_escaped_form(tmp_path):
    """`\\xNN` is a byte, `\\\\` and `\\"` are literal (the rule iw and the panel use)."""
    path = _supplicant(tmp_path, 'network={\n\tssid="a\\x20b\\\\c\\"d"\n}\n')
    assert ssid_from_supplicant(path) == 'a b\\c"d'


def test_ssid_is_none_when_the_file_is_absent(tmp_path):
    """A host with no supplicant has no expected SSID - it must not raise."""
    assert ssid_from_supplicant(str(tmp_path / "nope.conf")) is None


def test_ssid_is_none_without_a_network_block(tmp_path):
    path = _supplicant(tmp_path, "ctrl_interface=/var/run/wpa_supplicant\n")
    assert ssid_from_supplicant(path) is None


def test_ssid_is_none_when_the_block_has_no_ssid(tmp_path):
    path = _supplicant(tmp_path, "network={\n\tkey_mgmt=SAE\n}\n")
    assert ssid_from_supplicant(path) is None


def test_ssid_is_none_when_the_value_is_neither_quoted_nor_hex(tmp_path):
    path = _supplicant(tmp_path, "network={\n\tssid=not hex, not quoted\n}\n")
    assert ssid_from_supplicant(path) is None
