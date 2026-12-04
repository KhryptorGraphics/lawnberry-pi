"""The WebSocket hub's fan-out and its navigation topic (finish F29 GPS-05, WP4 review items).

- One client that stops reading (a full TCP window) is dropped after ``SEND_TIMEOUT_S`` instead of
  stalling the telemetry of every other client.
- A broadcast iterates over a snapshot: a client that disconnects or (un)subscribes while a send
  is awaited does not break the broadcast ("Set changed size during iteration").
- ``telemetry.navigation`` shows only what the current reading says: nothing of an earlier
  reading (its altitude, speed, HDOP, satellites) is carried into a later one.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.src.services import websocket_hub as hub_module
from backend.src.services.websocket_hub import WebSocketHub


class Socket:
    def __init__(self, hang: bool = False, on_send=None) -> None:
        self.hang = hang
        self.on_send = on_send
        self.frames: list[dict] = []
        self.closed_with: int | None = None

    async def send_text(self, text: str) -> None:
        if self.on_send is not None:
            callback, self.on_send = self.on_send, None
            await callback()
        if self.hang:
            await asyncio.Event().wait()  # a client that stopped reading
        self.frames.append(json.loads(text))

    async def close(self, code: int = 1000) -> None:
        self.closed_with = code


def _hub(**sockets: Socket) -> WebSocketHub:
    hub = WebSocketHub()
    for client_id, socket in sockets.items():
        hub.clients[client_id] = socket
        hub.subscriptions.setdefault("telemetry.navigation", set()).add(client_id)
    return hub


async def test_a_client_that_stops_reading_is_dropped_and_does_not_stall_the_others(monkeypatch):
    monkeypatch.setattr(hub_module, "SEND_TIMEOUT_S", 0.05)
    slow, fast = Socket(hang=True), Socket()
    hub = _hub(slow=slow, fast=fast)

    await asyncio.wait_for(hub.broadcast_to_topic("telemetry.navigation", {"n": 1}), timeout=1.0)
    await asyncio.sleep(0.01)  # the background close

    assert [f["data"] for f in fast.frames] == [{"n": 1}]
    assert "slow" not in hub.clients and "slow" not in hub.subscriptions["telemetry.navigation"]
    assert slow.closed_with == 1013
    assert "fast" in hub.clients

    await asyncio.wait_for(hub.broadcast({"n": 2}), timeout=1.0)
    assert fast.frames[-1] == {"n": 2}


async def test_a_client_leaving_during_a_broadcast_does_not_break_it():
    hub = _hub()

    async def leave() -> None:
        hub.disconnect("b")
        await asyncio.sleep(0)

    hub.clients.update({"a": Socket(on_send=leave), "b": Socket(), "c": Socket()})
    hub.subscriptions["telemetry.navigation"] = {"a", "b", "c"}

    await hub.broadcast_to_topic("telemetry.navigation", {"n": 1})

    assert hub.clients["a"].frames and hub.clients["c"].frames
    assert "b" not in hub.clients


async def test_a_client_that_reconnects_under_the_same_id_keeps_its_new_socket(monkeypatch):
    monkeypatch.setattr(hub_module, "SEND_TIMEOUT_S", 0.05)
    new = Socket()

    async def reconnect() -> None:
        hub.clients["x"] = new

    hub = _hub(x=Socket(hang=True, on_send=reconnect))
    await hub.broadcast_to_topic("telemetry.navigation", {"n": 1})
    assert hub.clients.get("x") is new


async def _navigation(hub: WebSocketHub, position: dict) -> dict:
    sent: list[tuple[str, dict]] = []

    async def capture(topic: str, data: dict) -> None:
        sent.append((topic, data))

    hub.broadcast_to_topic = capture  # type: ignore[method-assign]
    hub._broadcast_additional_topics = lambda *_a, **_k: asyncio.sleep(0)  # type: ignore
    await hub._broadcast_telemetry_topics({"position": position, "source": "hardware"})
    return next(data for topic, data in sent if topic == "telemetry.navigation")


async def test_a_later_reading_shows_none_of_an_earlier_readings_fields():
    hub = WebSocketHub()
    first = {
        "latitude": 48.1,
        "longitude": 11.5,
        "altitude": 545.0,
        "accuracy": 0.03,
        "speed": 0.4,
        "satellites": 22,
        "hdop": 0.6,
        "rtk_status": "RTK_FIXED",
        "gps_mode": "lc29h_uart",
    }
    await _navigation(hub, first)

    later = await _navigation(hub, {"latitude": 48.2, "longitude": 11.6, "rtk_status": "GPS_FIX"})

    position = later["position"]
    assert position["latitude"] == 48.2 and position["rtk_status"] == "GPS_FIX"
    for key in ("altitude", "accuracy", "speed", "satellites", "hdop", "gps_mode"):
        assert position[key] is None, key
    assert "speed_mps" not in later and "accuracy_m" not in later and "hdop" not in later


@pytest.mark.parametrize("stale", [True, False])
async def test_a_reading_without_a_position_shows_no_old_one(stale):
    hub = WebSocketHub()
    await _navigation(hub, {"latitude": 48.1, "longitude": 11.5, "altitude": 545.0})
    gone = await _navigation(hub, {"latitude": None, "stale": stale})
    assert gone["position"]["latitude"] is None and gone["position"]["altitude"] is None
