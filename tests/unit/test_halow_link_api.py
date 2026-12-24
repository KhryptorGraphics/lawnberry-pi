"""Tests for the HaLow link status API.

The mounted path is asserted explicitly: the router declares
prefix-relative paths and ``main.py`` mounts it under ``/api/v2``, so a
mismatch between the two would silently 404 the endpoint.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import halow as halow_router_module
from backend.src.models.halow_link import LinkState
from backend.src.services.halow_link_service import (
    PEER_NOT_CONFIGURED,
    HaLowLinkConfig,
    HaLowLinkService,
)
from tests.unit._halow_recordings import AP, AP_BSSID, AP_SSID, RecordedHost


class _StubService:
    """Stands in for the link service without touching the host."""

    def __init__(self) -> None:
        from backend.src.models.halow_link import HaLowLinkStatus

        self.status = HaLowLinkStatus(
            state=LinkState.UP,
            interface="wlan0",
            associated=True,
            peer_reachable=True,
            peer_addr="10.41.254.1",
            rtt_ms=6.9,
        )
        self.checks = 0
        self.recover_flags: list[bool] = []

    async def check_once(self, recover: bool = True):
        self.checks += 1
        self.recover_flags.append(recover)
        return self.status


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(halow_router_module.router, prefix="/api/v2")
    return app


@pytest.fixture
def stub():
    service = _StubService()
    halow_router_module.bind_halow_link_service(service)
    yield service
    halow_router_module.bind_halow_link_service(None)


def test_link_status_is_served_at_the_documented_path(stub):
    client = TestClient(_app())
    response = client.get("/api/v2/halow/link")
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "up"
    assert body["interface"] == "wlan0"
    assert body["associated"] is True
    assert body["peer_reachable"] is True
    assert body["rtt_ms"] == 6.9


def test_link_status_path_is_not_double_prefixed(stub):
    """A doubled /api/v2 prefix would 404 the documented URL."""
    client = TestClient(_app())
    assert client.get("/api/v2/api/v2/halow/link").status_code == 404


def test_force_check_endpoint_runs_a_check(stub):
    client = TestClient(_app())
    response = client.post("/api/v2/halow/link/check")
    assert response.status_code == 200
    assert stub.checks == 1
    assert response.json()["state"] == "up"


def test_force_check_endpoint_never_triggers_recovery():
    """The manual check is read-only: it must not act on the host.

    The endpoint is reachable from the LAN, so a caller polling it must
    not be able to restart the supplicant.
    """
    calls = []

    class _RecordingService:
        def __init__(self) -> None:
            from backend.src.models.halow_link import HaLowLinkStatus

            self.status = HaLowLinkStatus(state=LinkState.DOWN, interface="wlan0")

        async def check_once(self, recover: bool = True):
            calls.append(recover)
            return self.status

    service = _RecordingService()
    halow_router_module.bind_halow_link_service(service)
    try:
        client = TestClient(_app())
        response = client.post("/api/v2/halow/link/check")
        assert response.status_code == 200
        assert calls == [False], "the manual check must run without recovery"
    finally:
        halow_router_module.bind_halow_link_service(None)


def test_endpoints_report_unavailable_when_the_service_is_not_running():
    """Without the service the endpoint must say so, not report a stale link."""
    halow_router_module.bind_halow_link_service(None)
    client = TestClient(_app())
    response = client.get("/api/v2/halow/link")
    assert response.status_code == 503


def test_service_status_model_round_trips():
    from backend.src.models.halow_link import HaLowLinkStatus

    status = HaLowLinkStatus(state=LinkState.DEGRADED, interface="wlan0")
    payload = status.model_dump(mode="json")
    assert payload["state"] == "degraded"
    assert HaLowLinkStatus(**payload).state is LinkState.DEGRADED


def test_link_config_has_no_peer_and_no_expected_ssid_by_default():
    """Nothing is probed until a deployment names its access point."""
    config = HaLowLinkConfig()
    assert config.peer_addr is None
    assert config.expected_ssid is None
    assert config.unit_for("halow0") == "wpa_supplicant@halow0"


def test_link_config_does_not_guess_the_local_address():
    """The local HaLow address is board-specific and must not be defaulted.

    A default would be added to the wrong board's shared /16, where it
    creates an ARP conflict while `ip addr add` still exits 0.
    """
    config = HaLowLinkConfig()
    assert config.local_addr is None
    # With no address there is nothing to re-apply.
    assert config.reapply_address is False


def test_link_config_enables_reapplication_when_an_address_is_given():
    config = HaLowLinkConfig(local_addr="10.41.7.9/16")
    assert config.reapply_address is True


def test_link_config_never_reapplies_without_an_address():
    """An explicit True still needs an address to add."""
    config = HaLowLinkConfig(local_addr=None, reapply_address=True)
    assert config.reapply_address is False


def test_main_config_does_not_guess_the_local_address(monkeypatch):
    """The local HaLow address is board-specific and must not be guessed.

    A hard-coded address would be added to the wrong board's shared /16,
    where it creates an ARP conflict while `ip addr add` still exits 0.
    """
    from backend.src.main import _halow_link_config

    monkeypatch.delenv("HALOW_LOCAL_ADDR", raising=False)
    config = _halow_link_config()
    assert config.local_addr is None
    assert config.reapply_address is False


def test_main_config_uses_the_local_address_when_given(monkeypatch):
    from backend.src.main import _halow_link_config

    monkeypatch.setenv("HALOW_LOCAL_ADDR", "10.41.7.9/16")
    config = _halow_link_config()
    assert config.local_addr == "10.41.7.9/16"
    assert config.reapply_address is True


def test_main_config_reads_the_peer_the_expected_ssid_and_the_interface(monkeypatch):
    from backend.src.main import _halow_link_config

    monkeypatch.setenv("HALOW_PEER_ADDR", AP)
    monkeypatch.setenv("HALOW_EXPECTED_SSID", AP_SSID)
    monkeypatch.setenv("HALOW_IFACE", "halow0")
    monkeypatch.delenv("HALOW_BEYOND_ADDR", raising=False)
    assert _halow_link_config().beyond_addr is None, "the default route's gateway is asked"
    monkeypatch.setenv("HALOW_BEYOND_ADDR", "192.168.1.64")
    config = _halow_link_config()
    assert config.beyond_addr == "192.168.1.64"
    assert config.peer_addr == AP
    assert config.expected_ssid == AP_SSID
    assert config.interface == "halow0"


def test_main_config_has_no_peer_without_the_environment(monkeypatch):
    """The retired Pi Zero's 10.41.254.1 is no longer a default anyone probes."""
    from backend.src.main import _halow_link_config

    monkeypatch.delenv("HALOW_PEER_ADDR", raising=False)
    config = _halow_link_config()
    assert config.peer_addr is None


def test_main_config_warns_once_when_no_peer_is_configured(monkeypatch, caplog):
    """An unset peer is a configuration gap the operator must be told about at startup."""
    from backend.src.main import _halow_link_config

    monkeypatch.delenv("HALOW_PEER_ADDR", raising=False)
    with caplog.at_level("WARNING"):
        _halow_link_config()
    assert "HALOW_PEER_ADDR is not set" in caplog.text
    assert "/etc/default/halow-routing" in caplog.text


def test_main_config_derives_the_expected_ssid_from_the_supplicant(monkeypatch):
    """The access point is already in the station's supplicant file; do not require a copy."""
    import backend.src.main as main

    monkeypatch.delenv("HALOW_EXPECTED_SSID", raising=False)
    monkeypatch.setattr(main, "ssid_from_supplicant", lambda: "orangepi4pro-halow0")
    assert main._halow_link_config().expected_ssid == "orangepi4pro-halow0"


def test_main_config_prefers_the_environment_ssid_over_the_supplicant(monkeypatch):
    import backend.src.main as main

    monkeypatch.setenv("HALOW_EXPECTED_SSID", "from-env")
    monkeypatch.setattr(main, "ssid_from_supplicant", lambda: "from-supplicant")
    assert main._halow_link_config().expected_ssid == "from-env"


def test_main_config_reports_no_expected_ssid_when_the_supplicant_is_absent(monkeypatch):
    import backend.src.main as main

    monkeypatch.delenv("HALOW_EXPECTED_SSID", raising=False)
    monkeypatch.setattr(main, "ssid_from_supplicant", lambda: None)
    assert main._halow_link_config().expected_ssid is None


def test_main_config_leaves_recovery_off_by_default(monkeypatch):
    """Recovery is off by default: the backend is not privileged for it."""
    from backend.src.main import _halow_link_config

    monkeypatch.delenv("HALOW_ENABLE_RECOVERY", raising=False)
    config = _halow_link_config()
    assert config.enable_recovery is False


def test_main_config_can_enable_recovery_explicitly(monkeypatch):
    from backend.src.main import _halow_link_config

    monkeypatch.setenv("HALOW_ENABLE_RECOVERY", "1")
    config = _halow_link_config()
    assert config.enable_recovery is True


def test_link_service_is_importable_and_constructible():
    service = HaLowLinkService(HaLowLinkConfig())
    assert service.status.state is LinkState.UNKNOWN


def _live_app(host: RecordedHost, **cfg) -> tuple[TestClient, HaLowLinkService]:
    """The router over a real service whose commands answer with recorded output."""
    service = HaLowLinkService(
        HaLowLinkConfig(probe_timeout_s=3.0, **cfg),
        run=host.run,
        driver_of=host.driver_of,
        list_interfaces=host.list_interfaces,
    )
    halow_router_module.bind_halow_link_service(service)
    return TestClient(_app()), service


def test_check_now_runs_one_check_and_returns_the_access_point_fields():
    """POST /halow/link/check on the Pi 5's recordings: up over the radio, route on wlan0."""
    host = RecordedHost()
    try:
        client, service = _live_app(host, peer_addr=AP, expected_ssid=AP_SSID)
        assert service.status.last_checked is None
        body = client.post("/api/v2/halow/link/check").json()
        assert body["state"] == "up"
        assert (body["interface"], body["associated"], body["peer_reachable"]) == (
            "halow0",
            True,
            True,
        )
        assert (body["ssid"], body["bssid"]) == (AP_SSID, AP_BSSID)
        assert (body["expected_ssid"], body["on_expected_ap"]) == (AP_SSID, True)
        assert (body["peer_addr"], body["route_dev"]) == (AP, "wlan0")
        assert body["last_error"] is None and body["last_checked"] is not None
        assert host.pings() == [["ping", "-I", "halow0", "-c", "3", "-W", "3", AP]]
        # The GET serves the same snapshot the check just took.
        assert client.get("/api/v2/halow/link").json() == body
    finally:
        halow_router_module.bind_halow_link_service(None)


def test_check_now_without_a_peer_says_so_and_probes_nothing():
    host = RecordedHost()
    try:
        client, _ = _live_app(host)
        body = client.post("/api/v2/halow/link/check").json()
        assert body["state"] == "unknown"
        assert body["last_error"] == PEER_NOT_CONFIGURED
        assert body["peer_addr"] is None and body["ssid"] == AP_SSID
        assert host.pings() == []
    finally:
        halow_router_module.bind_halow_link_service(None)


def test_check_now_on_a_down_link_never_recovers_even_in_actuate_mode():
    host = RecordedHost(associated=False)
    try:
        client, _ = _live_app(
            host,
            peer_addr=AP,
            enable_recovery=True,
            failure_threshold=1,
            recovery_threshold=1,
            local_addr="10.41.7.9/16",
        )
        body = client.post("/api/v2/halow/link/check").json()
        assert body["state"] == "down"
        assert body["last_error"] == "not associated"
        assert not host.ran("systemctl restart") and not host.ran("ip addr add")
    finally:
        halow_router_module.bind_halow_link_service(None)
