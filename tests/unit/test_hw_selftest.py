"""The hardware self-test looks at a running mower without disturbing it."""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from backend.src.core import config_loader
from backend.src.models.hardware_config import (
    Bme280Config,
    HardwareConfig,
    Ina3221Config,
    ToFConfig,
)
from backend.src.services import hw_selftest
from backend.src.services.websocket_hub import websocket_hub


class Buses:
    """Stands in for smbus2: which device answers on which bus, and what was asked."""

    def __init__(self, answering):
        self.answering, self.asked = answering, []

    def SMBus(self, number):  # noqa: N802 (smbus2's name)
        @contextmanager
        def opened():
            yield SimpleNamespace(read_byte=lambda address: self._read(number, address))

        return opened()

    def _read(self, number, address):
        self.asked.append((number, address))
        if (number, address) not in self.answering:
            raise OSError("no answer")
        return 0


@pytest.fixture
def mower(monkeypatch):
    """The deployed Pi: every device on bus 3, the receiver behind the bridge, cameras left out."""
    hardware = HardwareConfig(
        tof_config=ToFConfig(bus=3, left_address=0x29, right_address=0x30, fitted=True),
        ina3221_config=Ina3221Config(bus=3, address=0x40),
        bme280_config=Bme280Config(bus=3, address=0x76),
    )
    monkeypatch.setattr(
        config_loader, "ConfigLoader", lambda: SimpleNamespace(load=lambda: (hardware, None))
    )
    monkeypatch.setattr(hw_selftest, "stereo_camera_probe", dict)
    monkeypatch.setattr(hw_selftest, "picamera_probe", dict)
    monkeypatch.setenv("GPS_DEVICE", "socket://127.0.0.1:5015")
    really = os.path.exists
    monkeypatch.setattr(os.path, "exists", lambda p: str(p).startswith("/dev/") or really(p))
    return monkeypatch


def test_it_never_opens_the_receivers_port(mower):
    """The port belongs to the RTK bridge (or to the backend's own reader). A second reader takes
    its bytes, and opening it at 9600 baud changed the speed under whoever was reading."""
    opened = []

    def refuse(device, *_args, **_kwargs):
        opened.append(device)
        raise OSError("not here")

    mower.setitem(sys.modules, "serial", SimpleNamespace(Serial=refuse))
    mower.setitem(sys.modules, "smbus2", Buses(set()))
    hw_selftest.run_selftest()
    assert opened == []


def test_the_receiver_is_judged_by_the_backends_own_reader(mower):
    fix = SimpleNamespace(rtk_status="RTK_FIXED")
    gps = SimpleNamespace(
        last_reading=fix, fix_status=lambda: {"state": "fresh", "age_s": 0.4, "stale": False}
    )
    mower.setitem(sys.modules, "smbus2", Buses(set()))
    mower.setattr(websocket_hub, "_sensor_manager", SimpleNamespace(gps=gps))
    summary = hw_selftest.run_selftest()["summary"]
    assert summary["gps_present"] is True and summary["gps_rtk_status"] == "RTK_FIXED"
    assert summary["overall_ok"] is True

    mower.setattr(websocket_hub, "_sensor_manager", None)
    summary = hw_selftest.run_selftest()["summary"]
    assert summary["gps_present"] is False and summary["gps_rtk_status"] is None
    assert summary["overall_ok"] is False


def test_the_devices_are_looked_for_where_the_configuration_puts_them(mower):
    """It looked on bus 1, which is off on the deployed Pi: everything is on bus 3 (R22)."""
    buses = Buses({(3, 0x40), (3, 0x29)})
    mower.setitem(sys.modules, "smbus2", buses)
    report = hw_selftest.run_selftest()
    assert set(buses.asked) == {(3, 0x29), (3, 0x30), (3, 0x40), (3, 0x76)}
    assert report["i2c"]["present"] == {"vl53l0x": ["0x29"], "ina3221": ["0x40"]}
    summary = report["summary"]
    assert summary["ina3221_present"] and summary["vl53l0x_present"]
    assert not summary["bme280_present"]
