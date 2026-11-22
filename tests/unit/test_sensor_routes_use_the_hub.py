"""Sensor status routes take the hub's configured SensorManager; power names a missing bus."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import sensors as sensors_router
from backend.src.services import sensor_manager as sensor_manager_module
from backend.src.services import tractor_wiring
from backend.src.services.websocket_hub import websocket_hub

ROUTES = [
    "health",
    "tof/status",
    "gps/status",
    "imu/status",
    "environmental/status",
    "power/status",
]


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(sensors_router.router, prefix="/api/v2")
    return TestClient(app)


@pytest.mark.parametrize("route", ROUTES)
def test_a_route_never_installs_a_bare_sensor_manager(client, monkeypatch, route):
    """A bare SensorManager() has no IMU/ToF/power config; the hub builds the configured one."""
    calls = []

    async def ensure():
        calls.append(route)
        return SimpleNamespace()  # nothing fitted: every route answers its empty summary

    def bare(*args, **kwargs):
        raise AssertionError("a route constructed SensorManager() itself")

    monkeypatch.setattr(websocket_hub, "_sensor_manager", None)
    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", ensure)
    monkeypatch.setattr(sensor_manager_module, "SensorManager", bare)
    assert client.get(f"/api/v2/sensors/{route}").status_code == 200
    assert calls == [route]
    assert websocket_hub._sensor_manager is None  # the route did not assign one either


def _power(bus: int):
    async def read_power():
        return None

    driver = SimpleNamespace(_cfg=SimpleNamespace(bus=bus, address=0x40))
    return SimpleNamespace(power=SimpleNamespace(read_power=read_power, _ina_driver=driver))


def test_power_status_names_a_bus_that_is_not_enabled(client, monkeypatch):
    async def ensure():
        return _power(bus=1)

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", ensure)
    real = tractor_wiring.i2c_bus_fault
    monkeypatch.setattr(tractor_wiring, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(
        tractor_wiring, "i2c_bus_fault", lambda bus: real(bus, exists=lambda p: False)
    )
    body = client.get("/api/v2/sensors/power/status").json()
    assert body["detail"] == "I2C bus 1 is not enabled on this computer"
    assert body["last_reading"] is None


def test_power_status_has_no_detail_when_the_bus_exists_or_in_simulation(client, monkeypatch):
    async def ensure():
        return _power(bus=1)

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", ensure)
    assert client.get("/api/v2/sensors/power/status").json()["detail"] is None  # simulation
    real = tractor_wiring.i2c_bus_fault
    monkeypatch.setattr(tractor_wiring, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(
        tractor_wiring, "i2c_bus_fault", lambda bus: real(bus, exists=lambda p: True)
    )
    assert client.get("/api/v2/sensors/power/status").json()["detail"] is None
