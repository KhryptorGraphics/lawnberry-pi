import math
import time
from types import SimpleNamespace

import pytest

from backend.src.api.dashboard import _battery_block
from backend.src.api.routers.controllers import power_channels
from backend.src.models.sensor_data import SensorData, SensorStatus
from backend.src.services.perimeter_recorder import PerimeterRecordingService
from backend.src.services.sensor_manager import PowerSensorInterface, SensorManager


def test_reading_from_ina_payload_reports_battery_metrics():
    reading = PowerSensorInterface._reading_from_payload(
        {"battery_voltage": 12.8, "battery_current_amps": -2.5, "battery_power_w": -32.0}
    )

    assert reading is not None
    assert math.isclose(reading.battery_voltage, 12.8, rel_tol=1e-6)
    assert math.isclose(reading.battery_current, -2.5, rel_tol=1e-6)
    assert math.isclose(reading.battery_power, -32.0, rel_tol=1e-6)


def test_reading_derives_battery_power_when_driver_omits_it():
    reading = PowerSensorInterface._reading_from_payload(
        {"battery_voltage": 12.5, "battery_current": 2.0}
    )

    assert reading is not None
    assert math.isclose(reading.battery_power, 25.0, rel_tol=1e-6)


def test_reading_ignores_floating_battery_voltage():
    reading = PowerSensorInterface._reading_from_payload(
        {"battery_voltage": 0.01, "battery_current_amps": 0.0}
    )

    assert reading is not None
    assert reading.battery_voltage is None
    assert reading.battery_power is None


def test_reading_is_none_without_ina_payload():
    assert PowerSensorInterface._reading_from_payload(None) is None
    assert PowerSensorInterface._reading_from_payload({}) is None


# ------------------------- the monitor answers, its battery lead does not -------------------------


class _Ina:
    """An INA3221 that is read without error; its battery channel gives what ``volts`` says."""

    last_read_ok = True

    def __init__(self) -> None:
        self.volts = 14.2
        self._last_read_ts = time.time()

    async def read_power(self):
        self._last_read_ts += 0.2
        return {
            "battery_voltage": self.volts,
            "battery_current_amps": 3.0,
            "battery_power_w": self.volts * 3.0,
        }


@pytest.fixture
async def lead_off():
    """The power interface after a good 14.2 V reading and one with the lead off."""
    power = PowerSensorInterface.__new__(PowerSensorInterface)
    power.status, power.last_reading, power._ina_driver = SensorStatus.ONLINE, None, _Ina()
    assert (await power.read_power()).battery_voltage == 14.2
    power._ina_driver.volts = 0.0
    await power.read_power()
    return power


async def test_the_voltage_before_is_not_carried_into_a_reading_without_one(lead_off):
    """An old 14.2 V with a new timestamp said that the engine runs."""
    reading = lead_off.last_reading
    assert reading.battery_voltage is None and reading.battery_power is None
    assert reading.battery_current == 3.0 and reading.stale is False


async def test_a_missing_voltage_is_shown_as_not_read_and_never_as_zero_volts(lead_off):
    manager = SimpleNamespace(power=lead_off)
    battery = power_channels(manager, False).channels[2]
    assert battery.state == "unavailable" and battery.voltage_v is None
    assert "no battery voltage" in battery.detail

    for data in (SensorData(power=lead_off.last_reading), None):
        block = _battery_block(data, manager)
        assert (block["voltage"], block["percentage"]) == (None, None)
        assert block["health"] == "unknown"


async def test_a_missing_voltage_is_no_power_stream_and_no_flat_battery_in_a_recording(lead_off):
    manager = SensorManager.__new__(SensorManager)
    manager.initialized = True

    async def read_all_sensors():
        return SensorData(power=lead_off.last_reading)

    manager.read_all_sensors = read_all_sensors
    assert await manager.generate_telemetry_streams() == []

    recorder = PerimeterRecordingService.__new__(PerimeterRecordingService)
    recorder._sensor_manager = manager
    frame = SimpleNamespace(power=None)
    await recorder._capture_sensor_data(frame)
    assert (frame.power.battery_voltage, frame.power.battery_soc) == (None, None)
    assert frame.power.battery_current == 3.0
