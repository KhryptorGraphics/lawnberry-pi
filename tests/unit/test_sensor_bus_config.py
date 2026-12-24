"""config/hardware.yaml places the ToF pair, INA3221 and BME280 on the software I2C bus (R22)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.src.core.config_loader import ConfigLoader
from backend.src.models.hardware_config import Bme280Config, Ina3221Config, ToFConfig
from backend.src.services.sensor_manager import SensorCoordinator, ToFSensorInterface
from backend.src.services.websocket_hub import WebSocketHub


async def test_the_shipped_bus_reaches_each_sensor_driver(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    hardware, _ = ConfigLoader().load()
    assert hardware.tof_config.bus == 3 and hardware.ina3221_config.bus == 3
    assert hardware.bme280_config.bus == 3 and hardware.bme280_config.address == 0x76
    hub = WebSocketHub()
    hub.bind_app_state(SimpleNamespace(hardware_config=hardware))
    manager = await hub._ensure_sensor_manager()
    # The pair ships with `fitted: false`, so nothing is opened; the bus the drivers will get is
    # still the shipped one, and the wiring is proven on a fitted copy of the same block.
    assert manager.tof.fitted is False
    assert manager.tof.i2c_bus == 3
    fitted = ToFSensorInterface(
        SensorCoordinator(), {"bus": 3, "fitted": True, "left_address": 0x29, "right_address": 0x30}
    )
    assert fitted._left._i2c_bus == 3 and fitted._right._i2c_bus == 3
    assert manager.environmental._driver._bus_num == 3
    assert manager.power._ina_driver._cfg.bus == 3


@pytest.mark.parametrize("model", [ToFConfig, Ina3221Config, Bme280Config])
def test_a_negative_bus_is_refused(model):
    with pytest.raises(ValidationError):
        model(bus=-1)


def test_a_bme280_address_must_be_7_bit():
    with pytest.raises(ValidationError):
        Bme280Config(address=0x80)


def test_the_vl53l0x_opens_the_configured_bus_by_number(monkeypatch):
    """Blinka's busio.I2C(board.SCL, board.SDA) is the header's I2C1 only: bus 3 is opened by
    its number."""
    from backend.src.drivers.sensors import vl53l0x_driver

    opened = []

    class LinuxI2C:
        MASTER = 0

        def __init__(self, bus_id, mode=0, baudrate=None):
            opened.append(bus_id)

    class BusioI2C:
        def __init__(self, *pins):
            raise AssertionError("the header pins must not be used")

    busio = types.ModuleType("busio")
    busio.I2C = BusioI2C
    linux = types.ModuleType("adafruit_blinka.microcontroller.generic_linux.i2c")
    linux.I2C = LinuxI2C
    monkeypatch.setitem(sys.modules, "busio", busio)
    monkeypatch.setitem(sys.modules, "adafruit_blinka.microcontroller.generic_linux.i2c", linux)
    monkeypatch.setattr(vl53l0x_driver, "_adafruit_i2c", {})
    first = vl53l0x_driver._adafruit_bus(3)
    assert vl53l0x_driver._adafruit_bus(3) is first and opened == [3]
    assert isinstance(first, BusioI2C) and first._i2c is not None
