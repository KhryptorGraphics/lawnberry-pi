"""An unknown GPS accuracy is reported as unknown (None), never as a made-up figure.

Review 4, found not fixed: the SIM debug position filled 5.0 m for an injection without
one (and turned a real 0.0 into 5.0), and the SIM GPS driver reported 3.0 m for a
non-RTK fix while labelling it ``unknown``, and 0.6 m for RTK fixed while labelling it
``assumed_rtk`` (the NMEA feed's assumption is 0.03 m). SIM only.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api import navigation as nav_api
from backend.src.drivers.sensors.gps_driver import GPSDriver
from backend.src.drivers.sensors.nmea_feed import _RTK_ACCURACY_M
from backend.src.models.sensor_data import GpsMode


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    app = FastAPI()
    app.include_router(nav_api.router)
    return TestClient(app)


@pytest.mark.parametrize(("sent", "shown"), [(None, None), (0.0, 0.0), (0.4, 0.4)])
def test_the_debug_position_reports_the_accuracy_it_was_given(client, sent, shown):
    body = {"latitude": 37.42, "longitude": -122.08}
    if sent is not None:
        body["accuracy_m"] = sent
    assert client.post("/api/v2/debug/gps/inject", json=body).status_code == 200
    assert client.get("/api/v2/nav/status").json()["position"]["accuracy_m"] == shown


async def _sim_reading(monkeypatch, mode: GpsMode):
    monkeypatch.setenv("SIM_MODE", "1")
    driver = GPSDriver({"mode": mode.value})
    await driver.initialize()
    await driver.start()
    return await driver.read_position()


async def test_a_sim_fix_without_rtk_has_an_unknown_accuracy(monkeypatch):
    reading = await _sim_reading(monkeypatch, GpsMode.NEO8M_UART)
    assert reading.rtk_status is None
    assert reading.accuracy_source == "unknown" and reading.accuracy is None


@pytest.mark.parametrize("mode", [GpsMode.F9P_USB, GpsMode.LC29H_UART])
async def test_a_sim_rtk_fix_reports_the_same_assumption_as_the_nmea_feed(monkeypatch, mode):
    reading = await _sim_reading(monkeypatch, mode)
    assert reading.rtk_status == "RTK_FIXED" and reading.accuracy_source == "assumed_rtk"
    assert reading.accuracy == _RTK_ACCURACY_M["RTK_FIXED"]
