"""The controller report's HaLow block, fed from the HaLow link service."""

from __future__ import annotations

import datetime as dt

import pytest

from backend.src.models.halow_link import HaLowLinkStatus, LinkState
from backend.src.services import controller_link_report as report
from backend.src.services.controller_link_service import ControllerLinkService
from backend.src.services.halow_link_service import HaLowLinkConfig

NOW = dt.datetime(2026, 12, 4, 12, 0, 0, tzinfo=dt.UTC)
CHANGED = NOW - dt.timedelta(minutes=5)
CHECKED = NOW - dt.timedelta(seconds=4)


class _Service:
    """Stands in for HaLowLinkService: only ``status`` and ``cfg`` are read."""

    def __init__(self, status: HaLowLinkStatus, interval_s: float = 10.0) -> None:
        self.status = status
        self.cfg = HaLowLinkConfig(check_interval_s=interval_s)


@pytest.fixture
def bind():
    def _bind(status: HaLowLinkStatus, interval_s: float = 10.0) -> _Service:
        service = _Service(status, interval_s)
        report.bind_halow_link_service(service)
        return service

    yield _bind
    report.bind_halow_link_service(None)


def _assert_peer_not_observable(halow) -> None:
    peer = halow.links.peer
    assert peer.state == "unavailable"
    assert peer.model_dump(exclude={"state"}) == dict.fromkeys(
        set(type(peer).model_fields) - {"state"}
    )
    assert "peer controller's HaLow link" in halow.detail
    assert "not observable from this controller" in halow.detail


def test_up_link_maps_every_field(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.UP,
            interface="halow0",
            associated=True,
            ssid="orangepi4pro-halow0",
            bssid="a8:dd:9f:4d:c6:b1",
            expected_ssid="orangepi4pro-halow0",
            on_expected_ap=True,
            peer_reachable=True,
            peer_addr="192.168.1.61",
            route_dev="wlan0",
            rtt_ms=6.9,
            consecutive_failures=0,
            reconnect_attempts=0,
            last_change=CHANGED,
            last_checked=CHECKED,
            recovery_mode="observe",
        )
    )
    halow = report.halow_status(now=NOW)
    local = halow.links.local
    assert halow.state == local.state == "up"
    assert (local.interface, local.associated, local.peer_reachable) == ("halow0", True, True)
    assert (local.ssid, local.bssid) == ("orangepi4pro-halow0", "a8:dd:9f:4d:c6:b1")
    assert (local.expected_ssid, local.on_expected_ap) == ("orangepi4pro-halow0", True)
    assert (local.peer_addr, local.route_dev, local.rtt_ms) == ("192.168.1.61", "wlan0", 6.9)
    assert (local.consecutive_failures, local.reconnect_attempts) == (0, 0)
    assert local.last_error is None
    assert (local.last_change, local.last_checked) == (CHANGED, CHECKED)
    assert local.recovery_mode == "observe"
    assert local.recovery_permitted is None  # no recovery attempted: not determined
    assert "stale" not in halow.detail
    _assert_peer_not_observable(halow)


def test_a_station_on_another_access_point_keeps_the_facts_that_show_it(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.DEGRADED,
            interface="halow0",
            associated=True,
            ssid="giggahalow",
            bssid="a8:dd:9f:4d:c6:17",
            expected_ssid="orangepi4pro-halow0",
            on_expected_ap=False,
            peer_reachable=True,
            peer_addr="192.168.1.61",
            consecutive_failures=1,
            last_error='associated to "giggahalow" (a8:dd:9f:4d:c6:17), not the expected '
            '"orangepi4pro-halow0"',
            last_checked=CHECKED,
        )
    )
    local = report.halow_status(now=NOW).links.local
    assert local.state == "degraded"
    assert (local.ssid, local.on_expected_ap) == ("giggahalow", False)
    assert "not the expected" in (local.last_error or "")


def test_a_silence_behind_the_access_point_reaches_the_report(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.DEGRADED,
            interface="halow0",
            associated=True,
            peer_reachable=True,
            beyond_addr="192.168.1.1",
            beyond_reachable=False,
            beyond_failures=4,
            last_error="the access point answers, nothing behind it does",
            last_checked=CHECKED,
        )
    )
    halow = report.halow_status(now=NOW)
    local = halow.links.local
    assert (local.state, local.peer_reachable) == ("degraded", True)
    assert (local.beyond_addr, local.beyond_reachable, local.beyond_failures) == (
        "192.168.1.1",
        False,
        4,
    )
    assert "nothing behind it does" in halow.detail


def test_degraded_link_keeps_the_association_and_the_error(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.DEGRADED,
            interface="wlan1",
            associated=True,
            peer_reachable=False,
            peer_addr="10.41.254.1",
            consecutive_failures=1,
            last_error="100% packet loss",
            last_change=CHANGED,
            last_checked=CHECKED,
        )
    )
    halow = report.halow_status(now=NOW)
    local = halow.links.local
    assert halow.state == local.state == "degraded"
    assert (local.associated, local.peer_reachable, local.rtt_ms) == (True, False, None)
    assert (local.consecutive_failures, local.last_error) == (1, "100% packet loss")
    _assert_peer_not_observable(halow)


def test_down_link_reports_that_this_process_may_not_recover_it(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.DOWN,
            interface="wlan1",
            associated=False,
            peer_reachable=False,
            peer_addr="10.41.254.1",
            consecutive_failures=4,
            reconnect_attempts=0,
            last_error="not associated (recovery is not enabled in this process; ...)",
            last_change=CHANGED,
            last_checked=CHECKED,
            recovery_permitted=False,
            recovery_mode="observe",
        )
    )
    halow = report.halow_status(now=NOW)
    local = halow.links.local
    assert halow.state == local.state == "down"
    assert (local.associated, local.peer_reachable) == (False, False)
    assert local.consecutive_failures == 4
    assert (local.recovery_mode, local.recovery_permitted) == ("observe", False)
    assert local.last_error.startswith("not associated")
    _assert_peer_not_observable(halow)


def test_unknown_before_the_first_check_reports_nothing_as_measured(bind):
    bind(HaLowLinkStatus())  # the service's initial snapshot
    halow = report.halow_status(now=NOW)
    local = halow.links.local
    assert halow.state == local.state == "unknown"
    # The model defaults these to False/0; nothing was probed, so they are not facts.
    assert (local.associated, local.peer_reachable) == (None, None)
    assert (local.ssid, local.bssid, local.on_expected_ap, local.route_dev) == (None,) * 4
    assert (local.consecutive_failures, local.reconnect_attempts) == (None, None)
    assert (local.last_checked, local.recovery_mode) == (None, "observe")
    # Nothing configured: no address is probed and no SSID is expected.
    assert (local.peer_addr, local.expected_ssid) == (None, None)
    assert "has not been checked yet" in halow.detail
    _assert_peer_not_observable(halow)


def test_unknown_without_a_radio_does_not_claim_a_probe(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.UNKNOWN,
            peer_addr="192.168.1.61",
            expected_ssid="orangepi4pro-halow0",
            last_error="no HaLow interface found",
            last_change=CHANGED,
            last_checked=CHECKED,
        )
    )
    halow = report.halow_status(now=NOW)
    local = halow.links.local
    assert halow.state == local.state == "unknown"
    assert local.interface is None
    assert (local.associated, local.peer_reachable, local.rtt_ms) == (None, None, None)
    assert (local.ssid, local.on_expected_ap, local.route_dev) == (None, None, None)
    # Configuration is reported even when nothing was measured.
    assert (local.peer_addr, local.expected_ssid) == ("192.168.1.61", "orangepi4pro-halow0")
    assert local.last_error == "no HaLow interface found"
    assert local.last_checked == CHECKED
    _assert_peer_not_observable(halow)


def test_a_status_the_monitor_stopped_refreshing_is_called_stale(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.UP,
            interface="wlan1",
            associated=True,
            peer_reachable=True,
            last_checked=NOW - dt.timedelta(seconds=120),
        ),
        interval_s=10.0,
    )
    halow = report.halow_status(now=NOW)
    assert halow.links.local.state == "up"  # the last observation, reported as such
    assert "stale" in halow.detail and "120 s" in halow.detail


def test_without_a_bound_service_the_block_is_unavailable_with_the_reason():
    report.bind_halow_link_service(None)
    halow = report.halow_status(now=NOW)
    assert halow.state == halow.links.local.state == halow.links.peer.state == "unavailable"
    assert "HaLow link service is not running" in halow.detail
    assert halow.links.local.recovery_mode is None
    assert halow.links.local.rtt_ms is None


def test_the_controllers_status_carries_the_bound_link(bind):
    bind(
        HaLowLinkStatus(
            state=LinkState.UP,
            interface="wlan1",
            associated=True,
            peer_reachable=True,
            rtt_ms=7.5,
            last_checked=dt.datetime.now(dt.UTC),
        )
    )
    status = ControllerLinkService(sim=True).status()
    assert status.halow.state == "up"
    assert status.halow.links.local.rtt_ms == 7.5
    assert status.halow.links.peer.state == "unavailable"
