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
    HaLowLinkConfig,
    HaLowLinkService,
)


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


def test_link_config_defaults_are_usable():
    config = HaLowLinkConfig()
    assert config.peer_addr is None
    assert config.unit_for("wlan0") == "wpa_supplicant@wlan0"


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


def test_main_config_reads_the_peer_and_interface(monkeypatch):
    from backend.src.main import _halow_link_config

    monkeypatch.setenv("HALOW_PEER_ADDR", "10.41.254.9")
    monkeypatch.setenv("HALOW_IFACE", "halow0")
    config = _halow_link_config()
    assert config.peer_addr == "10.41.254.9"
    assert config.interface == "halow0"


def test_main_config_leaves_the_peer_unset_without_env(monkeypatch):
    from backend.src.main import _halow_link_config

    monkeypatch.delenv("HALOW_PEER_ADDR", raising=False)
    assert _halow_link_config().peer_addr is None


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
