"""The ultrasonic pair is not on the mower yet: absence must be a declared state, not a fault.

`config/hardware.yaml` carries the whole block with `fitted: false`. That one word has to:

- keep every parameter, so fitting the pair is a one-line change and a re-run of the CLI;
- open nothing on the I2C bus and log no error (no GPIO, no probe);
- read ``not_fitted`` in /health, with the sensor manager's own reason;
- leave the ToF obstacle stop reading "unknown", which fails closed - absence is not permission.

And a pair declared *fitted* that does not answer must still be critical: this must not become a
way to silence a broken sensor.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import sensors as sensors_router
from backend.src.cli import sensor_commands
from backend.src.core.config_loader import ConfigLoader
from backend.src.core.health import HealthService
from backend.src.models import SensorStatus
from backend.src.services.sensor_manager import (
    SensorCoordinator,
    SensorManager,
    ToFSensorInterface,
)
from backend.src.services.websocket_hub import websocket_hub

#: The shipped shape: a GNSS, an IMU, the ToF block with the switch, the power monitor.
DECLARED = {
    "gps": {"type": "LC29H-DA"},
    "imu": {"type": "LSM9DS1"},
    "sensors": {"tof_config": {"fitted": False, "bus": 3}},
    "power_monitor": True,
}
ALL_ONLINE = dict(
    gps=SensorStatus.ONLINE,
    imu=SensorStatus.ONLINE,
    tof=SensorStatus.ONLINE,
    power=SensorStatus.ONLINE,
    environmental=SensorStatus.OFFLINE,
    stereo_camera=SensorStatus.OFFLINE,
)


def _manager(monkeypatch, **statuses: SensorStatus) -> SensorManager:
    manager = SensorManager()
    manager.initialized = True
    for name, status in statuses.items():
        getattr(manager, name).status = status
    monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)
    return manager


def _probe(tmp_path: Path, config: dict) -> dict:
    path = tmp_path / "hardware.yaml"
    path.write_text(yaml.safe_dump(config))
    return asyncio.run(HealthService(hardware_config_path=path)._async_sensor_health_probe())


def test_the_shipped_configuration_declares_the_pair_not_fitted():
    """The state the repo ships: the block is complete and the switch is off."""
    hardware, _ = ConfigLoader().load()
    tof = hardware.tof_config
    assert tof is not None, "the ToF block is what commissioning edits; it must stay"
    assert tof.fitted is False
    # Every parameter is already here, so fitting it changes one word and two comment markers.
    assert tof.bus == 3
    assert tof.left_address == 0x29
    assert tof.right_address == 0x30
    assert tof.left_shutdown_gpio is None and tof.right_shutdown_gpio is None


def test_the_interface_opens_nothing_when_the_pair_is_not_fitted():
    interface = ToFSensorInterface(SensorCoordinator(), {"fitted": False, "bus": 3})
    assert interface.fitted is False
    # No driver object at all: nothing can touch the bus or drive an XSHUT pin.
    assert interface._left is None and interface._right is None
    assert interface.unavailable_reason is not None
    assert "not fitted" in interface.unavailable_reason
    assert asyncio.run(interface.initialize()) is False
    assert interface.status is SensorStatus.OFFLINE


def test_the_sensor_status_payload_carries_the_reason():
    manager = SensorManager()
    manager.tof = ToFSensorInterface(SensorCoordinator(), {"fitted": False})
    payload = asyncio.run(manager.get_sensor_status())
    assert str(payload["tof_status"]) == "offline"
    assert "not fitted" in (payload["tof_reason"] or "")


def test_health_reads_not_fitted_with_the_managers_reason(tmp_path, monkeypatch):
    manager = _manager(monkeypatch, **{**ALL_ONLINE, "tof": SensorStatus.OFFLINE})
    manager.tof.unavailable_reason = (
        "not fitted (config/hardware.yaml sensors.tof_config.fitted is false)"
    )
    payload = _probe(tmp_path, DECLARED)
    tof = payload["components"]["tof"]
    assert tof["status"] == "not_fitted"
    assert tof["health"] == "not_fitted"
    assert "fitted is false" in tof["detail"]
    # Absence of a declared, unfitted part never raises the level.
    assert payload["status"] == "healthy"


def test_a_pair_declared_fitted_that_is_offline_is_still_critical(tmp_path, monkeypatch):
    """The switch must not become a way to hide a broken sensor."""
    _manager(monkeypatch, **{**ALL_ONLINE, "tof": SensorStatus.OFFLINE})
    payload = _probe(tmp_path, {**DECLARED, "sensors": {"tof_config": {"bus": 3}}})
    assert payload["components"]["tof"]["status"] == "offline"
    assert payload["status"] == "critical"


def test_the_commissioning_command_is_a_checklist_while_unfitted(monkeypatch, capsys):
    monkeypatch.setattr(
        sensor_commands, "_tof_config", lambda: {"fitted": False, "bus": 3, "left_address": 0x29}
    )
    assert asyncio.run(sensor_commands._tof_check()) == 0
    printed = capsys.readouterr().out
    assert "fitted=false" in printed
    assert "Not fitted" in printed
    assert "docs/tof-commissioning.md" in printed


def test_the_commissioning_command_refuses_a_missing_block(monkeypatch, capsys):
    monkeypatch.setattr(sensor_commands, "_tof_config", lambda: {})
    assert asyncio.run(sensor_commands._tof_check()) == 2
    assert "no sensors.tof_config block" in capsys.readouterr().out


def test_the_tof_route_says_not_fitted_rather_than_two_nulls(monkeypatch):
    """The surface an operator checks must name the state, not leave them guessing."""
    manager = SensorManager()
    manager.tof = ToFSensorInterface(SensorCoordinator(), {"fitted": False})

    async def _manager():
        return manager

    monkeypatch.setattr(websocket_hub, "_ensure_sensor_manager", _manager)
    app = FastAPI()
    app.include_router(sensors_router.router, prefix="/api/v2")
    body = TestClient(app).get("/api/v2/sensors/tof/status").json()
    assert body["status"] == "offline"
    assert "not fitted" in body["reason"]
    assert body["left"] is None and body["right"] is None
