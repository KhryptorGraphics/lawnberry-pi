"""The battery is on INA3221 channel 3. The driver is the source of truth;
every model or export that names the battery channel must agree with it."""

import inspect

from backend.src.api.routers import telemetry as telemetry_router
from backend.src.drivers.sensors.ina3221_driver import BATTERY_CHANNEL, INA3221Driver
from backend.src.models import telemetry_exchange
from backend.src.models.hardware_baseline import PowerSpecification
from backend.src.models.power_management import INA3221Reading


def test_driver_reads_the_battery_channel_registers():
    # INA3221 register map: channel n -> shunt 0x01 + 2(n-1), bus 0x02 + 2(n-1).
    index = BATTERY_CHANNEL - 1
    assert INA3221Driver._REG_SHUNT_VOLTAGES[index] == 0x01 + 2 * index
    assert INA3221Driver._REG_BUS_VOLTAGES[index] == 0x02 + 2 * index
    assert f"shunt_ohms_ch{BATTERY_CHANNEL}" in inspect.getsource(INA3221Driver)


def test_hardware_baseline_names_the_same_channel():
    channels = PowerSpecification().ina3221_channels
    battery = [name for name, role in channels.items() if role.lower() == "battery"]
    assert battery == [f"channel_{BATTERY_CHANNEL}"]


def test_power_reading_model_carries_the_battery_channel():
    fields = INA3221Reading.model_fields
    assert f"channel{BATTERY_CHANNEL}_voltage" in fields
    src = inspect.getsource(INA3221Reading)
    assert f"Channel {BATTERY_CHANNEL}: Battery" in src
    assert src.count(": Battery") == 1  # no other channel is called the battery


def test_telemetry_model_and_export_name_the_same_channel():
    assert f"Battery (Channel {BATTERY_CHANNEL})" in inspect.getsource(telemetry_exchange.PowerData)
    export_src = inspect.getsource(telemetry_router)
    assert 'f"ina3221_ch{BATTERY_CHANNEL}"' in export_src
    assert "ina3221_ch1" not in export_src
