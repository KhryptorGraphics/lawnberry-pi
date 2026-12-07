"""The IMU status endpoint reports the driver's own state, never a constant.

A stream that stopped must read ``unavailable`` with the age it reached; a running reader with
no sample must not claim 0.0. These are the cases a dashboard shows the operator.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.src.api.routers import sensors


class _Imu:
    """The hub's IMUSensorInterface: driver_status() is its own account of the IMU."""

    def __init__(self, status, reading=None, alive=True, raises=None):
        self._driver = MagicMock()
        self._driver._thread = MagicMock()
        self._driver._thread.is_alive.return_value = alive
        self.driver_status = MagicMock(return_value=status, side_effect=raises)
        self.read_imu = AsyncMock(return_value=reading)


def _patch(monkeypatch, imu):
    sm = MagicMock()
    sm.imu = imu
    monkeypatch.setattr(sensors.websocket_hub, "_ensure_sensor_manager", AsyncMock(return_value=sm))


@pytest.mark.asyncio
async def test_a_live_stream_reports_real_and_its_age(monkeypatch):
    reading = MagicMock()
    reading.model_dump.return_value = {"roll": 1.5, "source": "real"}
    imu = _Imu({"source": "real", "age_s": 0.003, "stream": {"sent": 526, "dropped": 0}}, reading)
    _patch(monkeypatch, imu)
    out = await sensors.get_imu_status()
    assert out.source == "real"
    assert out.last_read_age_s == 0.003
    assert out.running is True
    assert out.last_reading == {"roll": 1.5, "source": "real"}
    assert out.stream == {"sent": 526, "dropped": 0}


@pytest.mark.asyncio
async def test_a_stopped_stream_reports_unavailable_with_the_age_it_reached(monkeypatch):
    imu = _Imu(
        {
            "source": "unavailable",
            "age_s": 4.2,
            "detail": "last sample is 4.20 s old (stale after 0.2 s)",
        },
        reading=None,
    )
    _patch(monkeypatch, imu)
    out = await sensors.get_imu_status()
    assert out.source == "unavailable"
    assert out.last_read_age_s == 4.2
    assert out.last_reading is None
    assert "4.20 s old" in out.detail


@pytest.mark.asyncio
async def test_a_dead_reader_is_not_running(monkeypatch):
    _patch(monkeypatch, _Imu({"source": "unavailable", "age_s": None}, alive=False))
    assert (await sensors.get_imu_status()).running is False


@pytest.mark.asyncio
async def test_a_status_that_cannot_be_asked_is_reported_not_guessed(monkeypatch):
    imu = _Imu(None, raises=RuntimeError("driver exploded"))
    _patch(monkeypatch, imu)
    out = await sensors.get_imu_status()
    assert out.source == "unavailable"
    assert "could not be read" in out.detail


@pytest.mark.asyncio
async def test_no_imu_at_all_is_an_empty_summary(monkeypatch):
    sm = MagicMock()
    sm.imu = None
    monkeypatch.setattr(sensors.websocket_hub, "_ensure_sensor_manager", AsyncMock(return_value=sm))
    out = await sensors.get_imu_status()
    assert out.source is None and out.last_reading is None
