"""Sensor status routes take the hub's configured SensorManager; power names a missing bus."""

from __future__ import annotations

import asyncio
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


async def test_who_asks_during_the_set_up_waits_for_it(monkeypatch):
    """The telemetry loop sets the sensors up for seconds; /health, the dashboard ask meanwhile."""
    manager = sensor_manager_module.SensorManager()
    names = ["environmental", "gps", "imu", "power", "stereo_camera", "tof"]
    calls: list[str] = []
    ready = asyncio.Event()

    def slow(name: str):
        async def set_up() -> bool:
            calls.append(name)
            await ready.wait()
            return True

        return set_up

    for name in names:
        monkeypatch.setattr(getattr(manager, name), "initialize", slow(name))
    first = asyncio.create_task(manager.initialize())
    await asyncio.sleep(0)  # the telemetry loop's comes first
    with pytest.raises(TimeoutError):  # /health gives up after a while; the set-up goes on
        await asyncio.wait_for(manager.initialize(), 0.05)
    asking = asyncio.create_task(manager.initialize())
    ready.set()
    assert await first and await asking
    assert sorted(calls) == names, "a sensor was set up twice"
    await manager.shutdown()
    assert await manager.initialize() and len(calls) == 2 * len(names)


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
