"""telemetry.power says how old the battery reading is and that percent is an estimate."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from backend.src.models.sensor_data import PowerReading, SensorData
from backend.src.services.websocket_hub import websocket_hub


@pytest.fixture(autouse=True)
def _no_shared_telemetry_sample_from_another_test(monkeypatch):
    """The dashboard reads the hub's shared sample (``current_telemetry``); a test that swaps
    the telemetry source must not get the previous test's sample from that cache."""
    monkeypatch.setattr(websocket_hub, "_telemetry_cache", None)


async def _power_topic(monkeypatch, manager) -> dict:
    async def ensure():
        return manager

    sent: dict[str, dict] = {}

    async def capture(topic, data):
        sent[topic] = data

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", ensure)
    monkeypatch.setattr(websocket_hub, "_gps_warm_done", True)
    monkeypatch.setattr(websocket_hub, "broadcast_to_topic", capture)
    await websocket_hub._broadcast_telemetry_topics(await websocket_hub._generate_telemetry())
    return sent["telemetry.power"]


def _manager(power: PowerReading | None):
    async def read_all_sensors():
        return SensorData(power=power)

    return SimpleNamespace(
        initialized=True,
        read_all_sensors=read_all_sensors,
        _estimate_battery_soc=lambda volts: 64.0,
    )


@pytest.mark.parametrize("stale,age", [(False, 0.0), (True, 42.0)])
async def test_battery_block_carries_stale_age_and_percent_source(monkeypatch, stale, age):
    reading = PowerReading(
        battery_voltage=12.4,
        battery_current=-3.0,
        battery_power=-37.2,
        stale=stale,
        timestamp=datetime.now(UTC) - timedelta(seconds=age),
    )
    message = await _power_topic(monkeypatch, _manager(reading))
    battery = message["battery"]
    assert battery["percentage"] == 64.0 and battery["voltage"] == 12.4  # unchanged fields
    assert battery["percent_source"] == "voltage_estimate"
    assert battery["stale"] is stale and message["power"]["stale"] is stale
    assert battery["age_s"] == pytest.approx(age, abs=2.0)
    assert message["power"]["age_s"] == battery["age_s"]


async def test_no_power_reading_has_the_same_keys_with_nulls(monkeypatch):
    for manager in (_manager(None), None):
        battery = (await _power_topic(monkeypatch, manager))["battery"]
        assert battery["percentage"] is None
        assert battery["percent_source"] == "voltage_estimate"
        assert battery["stale"] is None and battery["age_s"] is None


async def test_a_reading_without_a_voltage_has_no_percentage_and_no_voltage(monkeypatch):
    """The battery lead is off: the monitor is read, and there is nothing to show."""
    message = await _power_topic(monkeypatch, _manager(PowerReading(battery_current=3.0)))
    assert message["battery"]["percentage"] is None and message["battery"]["voltage"] is None
    assert message["power"]["battery_voltage"] is None


async def test_dashboard_snapshot_carries_the_same_battery_keys(monkeypatch):
    import httpx

    from backend.src.main import app

    reading = PowerReading(
        battery_voltage=12.4, stale=True, timestamp=datetime.now(UTC) - timedelta(seconds=42)
    )
    for manager, stale in ((_manager(reading), True), (None, None)):

        async def ensure(manager=manager):
            return manager

        monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", ensure)
        monkeypatch.setattr(websocket_hub, "_gps_warm_done", True)
        monkeypatch.setattr(websocket_hub, "_telemetry_cache", None)  # a fresh read per case
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            battery = (await client.get("/api/v2/dashboard/telemetry")).json()["battery"]
        assert battery["percent_source"] == "voltage_estimate"
        assert battery["stale"] is stale
        assert (battery["age_s"] is None) is (stale is None)
