"""WebSocket resource bounds end to end (SEC20-02 bounds half, SEC3-09 handshake limit).

The real app and its routes, SIM_MODE on (``_authorize_websocket`` admits a simulator client, so
these tests are about what an ADMITTED client can spend, not about who is admitted: admission and
login binding wait on the authentication decision, D-15). Every client is a peer of its own.

* a socket per client and in total (503 + ``Retry-After``), and a handshake budget per client
  consulted before the credential (429 + ``Retry-After``);
* a frame over 4096 characters ends the socket with 1009, a frame flood with 1008;
* a topic name must be short and plain, a socket holds at most 32 of them, and nothing is left
  behind in the hub when it unsubscribes or closes.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect

from backend.src.api import status as status_api
from backend.src.api.routers import telemetry as telemetry_router
from backend.src.core.peer_address import TRUSTED_PROXIES_ENV
from backend.src.core.ws_policy import MAX_TOPICS_PER_CLIENT, HandshakeLimiter, WsRegistry
from backend.src.main import app
from backend.src.services.websocket_hub import websocket_hub

TELEMETRY = "/api/v2/ws/telemetry"
CONTROL = "/api/v2/ws/control"
STATUS = "/api/v2/ws/status"


@pytest.fixture
def registry(monkeypatch):
    """A fresh budget and a clean hub; the telemetry source is the simulator."""
    monkeypatch.setenv("SIM_MODE", "1")
    monkeypatch.delenv(TRUSTED_PROXIES_ENV, raising=False)
    fresh = WsRegistry()
    monkeypatch.setattr(telemetry_router, "ws_registry", fresh)
    monkeypatch.setattr(status_api, "ws_registry", fresh)  # acquires and releases in one budget
    monkeypatch.setattr(websocket_hub, "_telemetry_task", None)
    monkeypatch.setattr(websocket_hub, "telemetry_cadence_hz", 5.0)
    websocket_hub.clients.clear()
    websocket_hub.subscriptions.clear()
    yield fresh
    websocket_hub.clients.clear()
    websocket_hub.subscriptions.clear()


def _client(peer: str = "203.0.113.9") -> TestClient:
    return TestClient(app, client=(peer, 50000))


def _refused(client: TestClient, url: str) -> WebSocketDenialResponse:
    with pytest.raises(WebSocketDenialResponse) as refused:
        with client.websocket_connect(url):
            pass
    return refused.value


# ---- the connection and handshake budgets ------------------------------------------------------


def test_a_client_cannot_open_more_sockets_than_its_budget(registry):
    registry.max_per_peer = 2
    client = _client()
    with client.websocket_connect(CONTROL) as first, client.websocket_connect(CONTROL) as second:
        first.receive_text()
        second.receive_text()
        third = _refused(client, CONTROL)
        assert third.status_code == 503 and third.headers["retry-after"] == "5"
        # another client is not affected
        with _client("203.0.113.10").websocket_connect(CONTROL) as other:
            assert json.loads(other.receive_text())["event"] == "connection.established"
    assert registry.snapshot()["open"] == 0, "every slot was handed back"


def test_the_status_socket_spends_the_same_budget_and_gives_its_slot_back(registry):
    registry.max_per_peer = 1
    client = _client()
    with client.websocket_connect(STATUS) as ws:
        assert "battery_percentage" in ws.receive_json()
        refused = _refused(client, STATUS)
        assert refused.status_code == 503 and refused.headers["retry-after"] == "5"
        assert _refused(client, CONTROL).status_code == 503  # one budget for every socket
    with client.websocket_connect(STATUS) as ws:  # closing it handed the slot back
        assert "battery_percentage" in ws.receive_json()


def test_the_total_budget_holds_across_clients(registry):
    registry.max_total = 2
    with _client("203.0.113.1").websocket_connect(CONTROL) as a:
        a.receive_text()
        with _client("203.0.113.2").websocket_connect(CONTROL) as b:
            b.receive_text()
            assert _refused(_client("203.0.113.3"), CONTROL).status_code == 503
    assert registry.snapshot()["refused"] == {"total": 1}


def test_a_handshake_flood_is_refused_before_any_credential_is_looked_at(registry, monkeypatch):
    monkeypatch.setattr(registry, "handshakes", HandshakeLimiter(burst=2, rate_hz=0.001))
    authorized = []
    original = telemetry_router._authorize_websocket

    async def counting(websocket):
        authorized.append(1)
        return await original(websocket)

    monkeypatch.setattr(telemetry_router, "_authorize_websocket", counting)
    client = _client()
    for _ in range(2):
        with client.websocket_connect(CONTROL) as ws:
            ws.receive_text()
    refused = _refused(client, CONTROL)
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) >= 1
    assert len(authorized) == 2, "the refused handshake never reached the credential check"
    # another client has its own bucket
    with _client("203.0.113.10").websocket_connect(CONTROL) as ws:
        ws.receive_text()


def test_a_refused_socket_leaves_no_slot_behind(registry, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")  # a non-loopback peer without a credential: 401
    assert _refused(_client(), TELEMETRY).status_code == 401
    assert registry.snapshot()["open"] == 0


# ---- frames: size, rate, topics ----------------------------------------------------------------


def _frame(length: int) -> str:
    """A valid ``ping`` frame of exactly ``length`` characters."""
    prefix, suffix = '{"type":"ping","pad":"', '"}'
    return prefix + "x" * (length - len(prefix) - len(suffix)) + suffix


def _answers_until_closed(ws, frames: int) -> tuple[int, int | None]:
    """``(answers seen, close code or None)`` for ``frames`` frames just sent; never waits for
    ever (each handled frame is answered with exactly one frame)."""
    seen = 0
    for _ in range(frames):
        try:
            ws.receive_text()
        except WebSocketDisconnect as closed:
            return seen, closed.code
        seen += 1
    return seen, None


def test_an_oversized_frame_ends_the_connection(registry):
    """The ceiling is 4096 characters, written as a LITERAL (a test that sends
    ``MAX_MESSAGE_BYTES + 1`` would follow a mutant that raises the constant)."""
    with _client().websocket_connect(TELEMETRY) as ws:
        ws.receive_text()
        ws.send_text(_frame(4096))
        assert json.loads(ws.receive_text())["event"] == "pong", "4096 is within the ceiling"
        ws.send_text(_frame(4097))
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
        assert closed.value.code == 1009
    assert registry.snapshot()["open"] == 0


def test_a_frame_flood_ends_the_connection_and_creates_no_unbounded_state(registry):
    with _client().websocket_connect(TELEMETRY) as ws:
        ws.receive_text()
        for n in range(200):
            ws.send_json({"type": "subscribe", "topic": f"flood.{n % 20}"})
        seen, code = _answers_until_closed(ws, 200)
        assert code == 1008, f"the frame rate limit never ended the socket ({seen} answers)"
        assert 30 <= seen <= 60, "burst 40 at 20 a second, not 200 frames"
    assert websocket_hub.subscriptions == {}, "a closed socket leaves no topics behind"
    assert registry.snapshot()["open"] == 0


def test_the_control_socket_acks_but_not_a_flood(registry):
    with _client().websocket_connect(CONTROL) as ws:
        assert json.loads(ws.receive_text())["event"] == "connection.established"
        ws.send_text("{}")
        assert json.loads(ws.receive_text())["event"] == "ack"
        for _ in range(200):
            ws.send_text("{}")
        seen, code = _answers_until_closed(ws, 200)
        assert code == 1008, f"the frame rate limit never ended the socket ({seen} acks)"
        assert 30 <= seen <= 60


def test_distinct_one_kilobyte_topics_create_nothing(registry):
    """SEC20-02 repro 5, scaled down: each frame names a new 1 kB topic. The old route made one per
    frame (and the hub never forgot it); now each is refused and nothing is stored."""
    with _client().websocket_connect(TELEMETRY) as ws:
        ws.receive_text()
        for n in range(30):
            ws.send_json({"type": "subscribe", "topic": f"{n}-" + "t" * 1000})
        refused = 0
        for _ in range(30):
            event = json.loads(ws.receive_text())
            refused += event["event"] == "subscription.refused"
            assert len(event.get("topic", "")) <= 64, "the refusal does not echo a 1 kB name"
        assert refused == 30
        assert websocket_hub.subscriptions == {}


def test_a_client_holds_at_most_the_topic_limit(registry):
    with _client().websocket_connect(TELEMETRY) as ws:
        ws.receive_text()
        for n in range(MAX_TOPICS_PER_CLIENT + 1):
            ws.send_json({"type": "subscribe", "topic": f"t.{n}"})
        events = [json.loads(ws.receive_text()) for _ in range(MAX_TOPICS_PER_CLIENT + 1)]
        assert [e["event"] for e in events[:-1]] == [
            "subscription.confirmed"
        ] * MAX_TOPICS_PER_CLIENT
        assert events[-1]["event"] == "subscription.refused"
        assert events[-1]["reason"] == "too many subscriptions"
        ws.send_json({"type": "subscribe", "topic": "t.0"})  # re-subscribing is not a new topic
        assert json.loads(ws.receive_text())["event"] == "subscription.confirmed"
        assert len(websocket_hub.subscriptions) == MAX_TOPICS_PER_CLIENT
    assert websocket_hub.subscriptions == {}


def test_subscribe_unsubscribe_churn_leaves_nothing_behind(registry):
    with _client().websocket_connect(TELEMETRY) as ws:
        ws.receive_text()
        for n in range(15):
            ws.send_json({"type": "subscribe", "topic": f"churn.{n}"})
            ws.receive_text()
            ws.send_json({"type": "unsubscribe", "topic": f"churn.{n}"})
            ws.receive_text()
        assert websocket_hub.subscriptions == {}


def test_list_topics_shows_only_live_topics(registry):
    with _client().websocket_connect(TELEMETRY) as ws:
        ws.receive_text()
        ws.send_json({"type": "subscribe", "topic": "telemetry.power"})
        ws.receive_text()
        ws.send_json({"type": "subscribe", "topic": "telemetry.tof"})
        ws.receive_text()
        ws.send_json({"type": "unsubscribe", "topic": "telemetry.tof"})
        ws.receive_text()
        ws.send_json({"type": "list_topics"})
        # A telemetry push for the subscribed topic can arrive ahead of the reply.
        for _ in range(50):
            message = json.loads(ws.receive_text())
            if message.get("event") == "topics.list":
                break
        assert message["topics"] == ["telemetry.power"]
