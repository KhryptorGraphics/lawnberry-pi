from fastapi.testclient import TestClient

from backend.src.main import app


def test_handshake_allows_missing_subprotocol_header():
    client = TestClient(app)
    response = client.get(
        "/api/v2/ws/telemetry",
        headers={
            "connection": "Upgrade",
            "upgrade": "websocket",
            "sec-websocket-version": "13",
            "sec-websocket-key": "dGhlIHNhbXBsZSBub25jZQ==",
            # WebSocket topics require a bearer token (no loopback bypass).
            "authorization": "Bearer test-token",
        },
    )
    assert response.status_code == 101
    assert response.headers["sec-websocket-protocol"] == "telemetry.v1"


def test_websocket_accepts_requested_subprotocol():
    client = TestClient(app)
    with client.websocket_connect(
        "/api/v2/ws/telemetry",
        headers={"sec-websocket-protocol": "telemetry.v1"},
    ) as websocket:
        assert websocket.accepted_subprotocol == "telemetry.v1"


def test_legacy_websocket_accepts_requested_subprotocol():
    client = TestClient(app)
    with client.websocket_connect(
        "/ws/telemetry",
        headers={"sec-websocket-protocol": "telemetry.v1"},
    ) as websocket:
        assert websocket.accepted_subprotocol == "telemetry.v1"
