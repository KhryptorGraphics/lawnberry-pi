"""Who holds the GNSS receiver (audit GPS-04, finish F29).

The timezone lookup built a whole second ``SensorManager`` (every driver, the IMU's UART among
them) to read a position the hub already had, and ``SensorManager.shutdown`` stopped nothing, so a
throwaway manager kept its share of the receiver's reader alive.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.src.services import timezone_service
from backend.src.services.sensor_manager import SensorManager


@pytest.fixture(autouse=True)
def _no_cache(monkeypatch):
    monkeypatch.setattr(timezone_service, "_coordinate_cache", None)
    monkeypatch.delenv("LAWN_BERRY_DISABLE_GPS_TZ", raising=False)


def _hub_with(monkeypatch, reading) -> None:
    from backend.src.services.websocket_hub import websocket_hub

    manager = SimpleNamespace(gps=SimpleNamespace(last_reading=reading))
    monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)


def _no_second_manager(monkeypatch) -> list:
    built: list = []

    class Forbidden:
        def __init__(self, *a, **k):
            built.append(1)
            raise AssertionError("a second SensorManager was built")

    monkeypatch.setattr("backend.src.services.sensor_manager.SensorManager", Forbidden)
    return built


def test_the_timezone_lookup_reads_the_hubs_receiver_and_builds_no_second_manager(monkeypatch):
    _hub_with(monkeypatch, SimpleNamespace(latitude=48.1, longitude=11.5))
    built = _no_second_manager(monkeypatch)

    assert timezone_service._default_gps_lookup() == (48.1, 11.5)
    assert built == []


@pytest.mark.parametrize(
    "reading",
    [None, SimpleNamespace(latitude=None, longitude=11.5), SimpleNamespace(latitude=0.0,
     longitude=0.0), SimpleNamespace(latitude=float("nan"), longitude=11.5)],
)  # fmt: skip
def test_a_hub_with_no_position_yet_is_no_position_not_a_second_reader(monkeypatch, reading):
    _hub_with(monkeypatch, reading)
    built = _no_second_manager(monkeypatch)

    assert timezone_service._default_gps_lookup() is None
    assert built == []


async def test_shutting_a_manager_down_stops_its_gnss_driver():
    manager = SensorManager()
    stopped: list[bool] = []

    class Driver:
        async def stop(self) -> None:
            stopped.append(True)

    manager.gps._driver = Driver()
    manager.gps.last_reading = SimpleNamespace(latitude=1.0)

    await manager.shutdown()

    assert stopped == [True]
    assert manager.gps.last_reading is None and await manager.gps.read_gps() is None
    assert manager.initialized is False
