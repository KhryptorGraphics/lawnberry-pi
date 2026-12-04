import math

from backend.src.services.sensor_manager import PowerSensorInterface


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
