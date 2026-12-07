"""Contract: GET /api/v2/controllers, the telemetry.controllers topic, GET /api/v2/power/channels.

Also holds plan/2026-11-22-alignment/05-controller-api.md to the code: every
JSON example in that file must validate against the response models.
"""

import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from backend.src.api.routers.controllers import power_channels
from backend.src.main import app
from backend.src.models.controller_link import ControllersStatus, PowerChannels
from backend.src.models.sensor_data import PowerReading, SensorStatus
from backend.src.services.websocket_hub import CONTROLLERS_TOPIC_PERIOD_S, WebSocketHub

DOC = Path(__file__).resolve().parents[2] / "plan/2026-11-22-alignment/05-controller-api.md"


def _keys(model: type) -> set[str]:
    return set(model.model_fields)


@pytest.mark.asyncio
async def test_get_controllers_schema_in_sim():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v2/controllers")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == _keys(ControllersStatus)
    status = ControllersStatus.model_validate(body)
    assert status.simulated is True and status.source == "simulated"  # SIM_MODE=1
    assert status.authority == "observe" and status.failover.action_taken == "none"
    assert status.local.role == "primary" and status.peer.role == "backup"
    assert status.peer.status in {"ok", "late", "lost"}
    assert status.heartbeat.state == "simulated" and status.heartbeat.missing == []
    assert (status.heartbeat.period_ms, status.heartbeat.lost_after_ms) == (200, 600)
    # Not simulated even in SIM: nothing is known about these, so no values appear.
    assert status.relays.peer.pto.contact == "no_readback"
    assert status.relays.local.engine_stop.contact == "not_wired"
    assert status.halow.state == "unavailable"
    assert set(body["halow"]["links"]["local"]) >= {
        "state",
        "interface",
        "associated",
        "peer_reachable",
        "peer_addr",
        "rtt_ms",
        "consecutive_failures",
        "reconnect_attempts",
        "last_error",
        "last_change",
        "last_checked",
    }


class _Client:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))


@pytest.mark.asyncio
async def test_controllers_topic_envelope_payload_and_rate():
    hub, client = WebSocketHub(), _Client()
    hub.clients["c"] = client
    await hub.subscribe("c", "telemetry.controllers")
    for _ in range(3):  # three telemetry cycles within one period
        await hub._broadcast_additional_topics({})
    sent = [m for m in client.messages if m["event"] == "telemetry.data"]
    assert {m["topic"] for m in sent} == {"telemetry.controllers"}
    # R1 (constitution: UI telemetry is 5 Hz minimum): one message per 0.2 s, never slower.
    assert len(sent) == 1 and CONTROLLERS_TOPIC_PERIOD_S == 0.2
    assert set(sent[0]) == {"event", "topic", "timestamp", "data"}
    assert sent[0]["event"] == "telemetry.data"
    assert set(sent[0]["data"]) == _keys(ControllersStatus)
    assert ControllersStatus.model_validate(sent[0]["data"]).simulated is True

    hub._controllers_due -= CONTROLLERS_TOPIC_PERIOD_S  # one period later
    await hub._broadcast_additional_topics({})
    assert len([m for m in client.messages if m["event"] == "telemetry.data"]) == 2


def _manager(status: SensorStatus, reading: PowerReading | None, read_ts: float | None):
    driver = SimpleNamespace(_last_read_ts=read_ts)
    return SimpleNamespace(
        power=SimpleNamespace(status=status, last_reading=reading, _ina_driver=driver)
    )


def test_power_channels_marking():
    reading = PowerReading(battery_voltage=12.5, battery_current=-2.0, battery_power=-25.0)
    live = power_channels(_manager(SensorStatus.ONLINE, reading, time.time() - 5), False)
    ch1, ch2, ch3 = live.channels
    assert [c.channel for c in live.channels] == [1, 2, 3]
    assert (ch3.role, ch3.state, ch3.voltage_v, ch3.current_a, ch3.power_w) == (
        "battery",
        "real",
        12.5,
        -2.0,
        -25.0,
    )
    assert 4.9 < ch3.age_s < 6  # a held reading shows its age
    for unused in (ch1, ch2):
        assert (unused.role, unused.state) == ("unused", "unused")
        assert (unused.voltage_v, unused.current_a, unused.power_w, unused.age_s) == (None,) * 4

    sim = power_channels(_manager(SensorStatus.ONLINE, reading, time.time()), True)
    assert sim.simulated is True and sim.channels[2].state == "simulated"

    for manager in (
        None,
        _manager(SensorStatus.OFFLINE, reading, time.time()),
        _manager(SensorStatus.ONLINE, None, None),
    ):
        battery = power_channels(manager, False).channels[2]
        assert battery.state == "unavailable" and battery.detail
        assert (battery.voltage_v, battery.current_a, battery.power_w, battery.age_s) == (None,) * 4


@pytest.mark.asyncio
async def test_get_power_channels_schema():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v2/power/channels")
    assert resp.status_code == 200
    body = PowerChannels.model_validate(resp.json())
    assert body.sensor == "ina3221" and [c.role for c in body.channels] == [
        "unused",
        "unused",
        "battery",
    ]


def test_api_document_examples_match_the_models():
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", DOC.read_text(), re.DOTALL)]
    statuses = [b for b in blocks if "failover" in b]
    envelopes = [b for b in blocks if b.get("topic") == "telemetry.controllers"]
    power = [b for b in blocks if "channels" in b]
    assert len(statuses) == 3 and len(envelopes) == 1 and len(power) >= 1
    for body in [*statuses, envelopes[0]["data"]]:
        # Round trip: a renamed, removed or added field anywhere in the tree fails here.
        assert ControllersStatus.model_validate(body).model_dump(mode="json") == body
    for body in power:
        assert PowerChannels.model_validate(body).model_dump(mode="json") == body
    states = {(b["simulated"], b["heartbeat"]["state"], b["failover"]["state"]) for b in statuses}
    assert states == {
        (True, "simulated", "peer_validated"),
        (False, "not_configured", "not_configured"),
        (False, "running", "fault_latched"),
    }
