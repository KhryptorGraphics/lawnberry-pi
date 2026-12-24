"""What the backend reports for a sensor that is not fitted, has no driver, or has no reading.

- ``/health``: a sensor ``config/hardware.yaml`` does not declare fitted reads ``not_fitted`` and
  never raises the level; a declared sensor that is offline stays critical.
- The GNSS without a driver is OFFLINE with the import error as its reason, never a position.
- ``/api/v1/status``: the battery figure is the sensor manager's reading, or null.

Real objects throughout: a real ``SensorManager`` stands in the hub's slot, its interfaces carry
the statuses and readings, and the GNSS driver import fails for real (``sys.modules`` entry None).
"""

from __future__ import annotations

import sys

import pytest
import yaml

from backend.src.api import rest_v1
from backend.src.core.health import HealthService
from backend.src.models import GpsMode, SensorStatus
from backend.src.models.sensor_data import PowerReading
from backend.src.services.sensor_manager import (
    GPSSensorInterface,
    SensorCoordinator,
    SensorManager,
)
from backend.src.services.websocket_hub import websocket_hub

GPS_DRIVER_MODULE = "backend.src.drivers.sensors.gps_driver"
# GPS, IMU, the ToF pair and the INA3221 declared; no BME280, no stereo camera.
DECLARED = {
    "gps": {"type": "LC29H-DA"},
    "imu": {"type": "LSM9DS1"},
    "sensors": {"tof": ["left", "right"]},
    "power_monitor": True,
}


def _service(tmp_path, config: dict | None) -> HealthService:
    path = tmp_path / "hardware.yaml"
    if config is not None:
        path.write_text(yaml.safe_dump(config))
    return HealthService(hardware_config_path=path)


def _manager(monkeypatch, **statuses: SensorStatus) -> SensorManager:
    manager = SensorManager()
    manager.initialized = True
    for name, status in statuses.items():
        getattr(manager, name).status = status
    monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)
    return manager


ALL_ONLINE = dict(
    gps=SensorStatus.ONLINE,
    imu=SensorStatus.ONLINE,
    tof=SensorStatus.ONLINE,
    power=SensorStatus.ONLINE,
    environmental=SensorStatus.OFFLINE,
    stereo_camera=SensorStatus.OFFLINE,
)


async def test_a_sensor_the_config_does_not_declare_is_not_fitted_and_not_a_fault(
    tmp_path, monkeypatch
):
    _manager(monkeypatch, **ALL_ONLINE)
    payload = await _service(tmp_path, DECLARED)._async_sensor_health_probe()
    assert payload["status"] == "healthy"
    for name in ("environmental", "stereo_camera"):
        assert payload["components"][name]["status"] == "not_fitted"
        assert payload["components"][name]["health"] == "not_fitted"
    assert payload["components"]["imu"] == {"status": "online", "health": "healthy"}


async def test_a_declared_sensor_that_is_offline_is_still_critical(tmp_path, monkeypatch):
    _manager(monkeypatch, **{**ALL_ONLINE, "imu": SensorStatus.OFFLINE})
    payload = await _service(tmp_path, DECLARED)._async_sensor_health_probe()
    assert payload["status"] == "critical"
    assert payload["components"]["imu"] == {"status": "offline", "health": "critical"}


async def test_without_a_readable_config_every_sensor_is_judged_on_its_status(
    tmp_path, monkeypatch
):
    _manager(monkeypatch, **ALL_ONLINE)
    payload = await _service(tmp_path, None)._async_sensor_health_probe()
    assert payload["status"] == "critical"  # the offline BME280 is not excused
    assert payload["components"]["environmental"]["status"] == "offline"


@pytest.mark.parametrize("sim", ["0", "1"])
async def test_a_gnss_without_a_driver_is_offline_with_the_reason_and_no_position(monkeypatch, sim):
    monkeypatch.setenv("SIM_MODE", sim)
    monkeypatch.setitem(sys.modules, GPS_DRIVER_MODULE, None)  # the import fails for real
    gps = GPSSensorInterface(GpsMode.LC29H_UART, SensorCoordinator())
    assert await gps.initialize() is False
    assert gps.status == SensorStatus.OFFLINE
    assert await gps.read_gps() is None and gps.last_reading is None
    assert GPS_DRIVER_MODULE in gps.unavailable_reason
    assert gps.fix_status() == {
        "state": "unavailable",
        "age_s": None,
        "reason": gps.unavailable_reason,
    }


async def test_health_carries_the_gnss_reason(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, GPS_DRIVER_MODULE, None)
    manager = _manager(monkeypatch, **{**ALL_ONLINE, "gps": SensorStatus.OFFLINE})
    payload = await _service(tmp_path, DECLARED)._async_sensor_health_probe()
    assert payload["status"] == "critical"
    gps = payload["components"]["gps"]
    assert gps["status"] == "offline" and gps["detail"] == manager.gps.unavailable_reason


async def test_the_v1_battery_figure_is_null_without_a_sensor_manager(monkeypatch):
    monkeypatch.setattr(websocket_hub, "_sensor_manager", None)
    assert (await rest_v1.get_status()).battery_percentage is None


async def test_the_v1_battery_figure_is_the_sensor_managers_reading(monkeypatch):
    manager = _manager(monkeypatch)
    manager.power.last_reading = PowerReading(battery_voltage=12.25)  # halfway, 11.5 to 13.0 V
    assert (await rest_v1.get_status()).battery_percentage == 50.0
    manager.power.last_reading = PowerReading(battery_voltage=12.25, stale=True)
    assert (await rest_v1.get_status()).battery_percentage is None  # a failed read is no figure
    manager.power.last_reading = None
    assert (await rest_v1.get_status()).battery_percentage is None
