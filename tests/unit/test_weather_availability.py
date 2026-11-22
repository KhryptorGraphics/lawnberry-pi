"""/weather/current and /weather/planning-advice say what they can and cannot claim."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import weather as weather_router
from backend.src.services.weather_service import (
    PROVIDES_NOTE,
    UNAVAILABLE_REASON,
    weather_service,
)

OLD_KEYS = {"timestamp", "source", "temperature_c", "humidity_percent", "pressure_hpa"}


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(weather_router.router, prefix="/api/v2")
    return TestClient(app)


def _sensors(monkeypatch, **reading):
    """Make the weather service see a sensor manager whose BME280 holds ``reading``."""
    env = SimpleNamespace(last_reading=SimpleNamespace(altitude=None, **reading))
    monkeypatch.setattr(
        weather_service, "_sensor_manager_getter", lambda: SimpleNamespace(environmental=env)
    )


def test_unavailable_when_there_is_no_sensor_manager(client, monkeypatch):
    monkeypatch.setattr(weather_service, "_sensor_manager_getter", None)
    body = client.get("/api/v2/weather/current").json()
    assert OLD_KEYS <= set(body)
    assert body["source"] == "unavailable" and body["temperature_c"] is None
    assert body["available"] is False and body["reason"] == UNAVAILABLE_REASON
    assert body["simulated"] is False
    assert body["provides"] == {
        "temperature": False,
        "humidity": False,
        "pressure": False,
        "rain": False,
        "wind": False,
        "forecast": False,
    }
    assert (
        body["provides_note"]
        == PROVIDES_NOTE
        == ("No rain, wind or forecast source is configured.")
    )
    advice = client.get("/api/v2/weather/planning-advice").json()
    assert advice["advice"] == "insufficient-data" and advice["reasons"] == ["no-sensor-data"]
    assert advice["available"] is False


def test_available_reading_is_marked_simulated_under_sim_mode(client, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    _sensors(monkeypatch, temperature=22.3, humidity=56.0, pressure=1013.5)
    body = client.get("/api/v2/weather/current").json()
    assert OLD_KEYS <= set(body)
    assert body["source"] == "bme280" and body["temperature_c"] == 22.3
    assert body["available"] is True and body["reason"] is None
    assert body["simulated"] is True
    assert body["provides"]["temperature"] and body["provides"]["humidity"]
    assert body["provides"]["pressure"]
    assert body["provides"]["rain"] is False and body["provides"]["wind"] is False
    assert body["provides"]["forecast"] is False
    advice = client.get("/api/v2/weather/planning-advice").json()
    assert advice["advice"] == "proceed" and advice["reasons"] == []
    assert advice["available"] is True and advice["simulated"] is True


def test_real_reading_is_not_marked_simulated(client, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    _sensors(monkeypatch, temperature=11.0, humidity=80.0, pressure=1001.0)
    body = client.get("/api/v2/weather/current").json()
    assert body["available"] is True and body["simulated"] is False


def test_provides_reflects_what_the_sensor_returned(client, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    _sensors(monkeypatch, temperature=11.0, humidity=None, pressure=None)
    provides = client.get("/api/v2/weather/current").json()["provides"]
    assert provides["temperature"] is True
    assert provides["humidity"] is False and provides["pressure"] is False


def test_openweather_is_never_asked_because_no_coordinates_are_passed(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        weather_service.ow_client, "fetch_current", lambda *a: calls.append(a) or {"x": 1}
    )
    monkeypatch.setattr(weather_service, "_sensor_manager_getter", None)
    client.get("/api/v2/weather/current")
    client.get("/api/v2/weather/planning-advice")
    assert calls == []
