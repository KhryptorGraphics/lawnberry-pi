"""Review findings 5, 7, 9 and 10 (f4353df / cbc5eed). SIM only.

5.  resume continues from the saved waypoint, blade off for the transit leg,
    and only after the transit was checked against the saved zones
7.  the debug injection routes exist only under SIM_MODE
9.  the controller-link display latch can be re-armed; a failed bind is retried
10. a failed INA3221 read keeps its original timestamp and is marked stale
"""

import asyncio
import json
import math
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from _tractor_fakes import alta_heard

from backend.src.api.routers import controllers as controllers_router
from backend.src.api.routers import sensors as sensors_router
from backend.src.main import app
from backend.src.models import LatLng, Position
from backend.src.models.controller_link import FailoverState
from backend.src.models.mission import MissionWaypoint
from backend.src.models.sensor_data import SensorStatus
from backend.src.nav.geofence_validator import first_blocked_leg, transit_blocker
from backend.src.safety.estop_handler import estop_active
from backend.src.services import controller_link_service as link_module
from backend.src.services import mission_service as mission_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.controller_link_service import ControllerLinkService
from backend.src.services.mission_service import MissionService
from backend.src.services.navigation_service import NavigationService
from backend.src.services.sensor_manager import PowerSensorInterface
from backend.src.services.tractor_service import TractorControlService


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ------------------------------- 5: resume -------------------------------

# A 200 m square yard around (40.0, -75.0) with one exclusion zone in its north-east.
YARD = [(39.999, -75.001), (39.999, -74.999), (40.001, -74.999), (40.001, -75.001)]
POND = [(40.0004, -74.9996), (40.0004, -74.9992), (40.0008, -74.9992), (40.0008, -74.9996)]


def _zone(zone_id: str, zone_type: str, ring: list[tuple[float, float]]) -> dict:
    return {
        "zone_id": zone_id,
        "zone_type": zone_type,
        "geometry": {"type": "Polygon", "coordinates": [[[lon, lat] for lat, lon in ring]]},
    }


def _save_zones(tmp_path, monkeypatch, zones: list[dict]) -> None:
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": zones}))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))


@pytest.fixture
def yard(tmp_path, monkeypatch):
    _save_zones(
        tmp_path, monkeypatch, [_zone("yard", "boundary", YARD), _zone("pond", "exclusion", POND)]
    )


@pytest.fixture
async def paused(monkeypatch):
    """A three-waypoint mission parked at waypoint 1, as an E-stop leaves it."""
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = "running"
    nav = NavigationService()
    nav.navigation_state.current_position = Position(latitude=40.0, longitude=-75.0)
    nav.navigation_state.heading = 0.0
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)
    mission = await missions.create_mission(
        "stripes",
        [
            MissionWaypoint(lat=40.0002, lon=-75.0005, blade_on=True),
            MissionWaypoint(lat=40.0005, lon=-75.0005, blade_on=True),
            MissionWaypoint(lat=40.0008, lon=-75.0005, blade_on=True),
        ],
    )
    status = missions.mission_statuses[mission.id]
    status.status = "running"
    nav.navigation_state.current_waypoint_index = 1
    missions.halt_for_estop()
    assert status.status == "paused"
    yield missions, mission, nav, tractor
    for task in list(missions.mission_tasks.values()):
        task.cancel()
    await asyncio.sleep(0)


def test_transit_validator_boundary_and_exclusion():
    yard = [[LatLng(latitude=a, longitude=b) for a, b in YARD]]
    pond = [[LatLng(latitude=a, longitude=b) for a, b in POND]]
    here = LatLng(latitude=40.0, longitude=-75.0)
    assert transit_blocker(yard, pond, here, LatLng(latitude=40.0005, longitude=-75.0005)) is None
    assert transit_blocker(yard, pond, here, here) is None
    assert "boundary" in transit_blocker(yard, pond, here, LatLng(latitude=40.002, longitude=-75.0))
    assert "exclusion" in transit_blocker(
        yard, pond, here, LatLng(latitude=40.0009, longitude=-74.999)
    )
    outside = LatLng(latitude=40.01, longitude=-75.0)
    assert "boundary" in transit_blocker(yard, pond, outside, here)
    assert "boundary" in transit_blocker([], pond, here, here)


def test_a_path_is_refused_at_its_first_leg_that_may_not_be_driven():
    yard = [[LatLng(latitude=a, longitude=b) for a, b in YARD]]
    pond = [[LatLng(latitude=a, longitude=b) for a, b in POND]]
    here = LatLng(latitude=40.0, longitude=-75.0)
    near = LatLng(latitude=40.0005, longitude=-75.0005)
    outside = LatLng(latitude=40.002, longitude=-75.0)
    over_the_pond = LatLng(latitude=40.0009, longitude=-74.999)
    unknown = LatLng.model_construct(latitude=math.nan, longitude=-75.0)

    def first(*points, margin=0.0):
        return first_blocked_leg(yard, pond, points, [margin] * (len(points) - 1))

    assert first(here, near, near, here, margin=0.5) is None
    assert first(here, near, here, over_the_pond, outside)[0] == 2
    assert "exclusion" in first(here, near, here, over_the_pond, outside)[1]
    assert first(here, outside, here, over_the_pond)[0] == 0
    leg, why = first(here, near, unknown, here)
    assert leg == 1 and "boundary" in why
    assert first(here, near, margin=math.nan)[0] == 0


async def test_halt_saves_the_waypoint_and_resume_continues_from_it(paused, yard):
    missions, mission, nav, tractor = paused
    assert missions.mission_statuses[mission.id].current_waypoint_index == 1
    nav.navigation_state.current_waypoint_index = 0  # whatever happened to it meanwhile
    seen = []
    real = tractor.apply

    async def spy(cmd, source="operator"):
        seen.append((nav.navigation_state.current_waypoint_index, cmd.blade_engaged))
        return await real(cmd, source=source)

    tractor.apply = spy
    await missions.resume_mission(mission.id)
    await asyncio.sleep(0.5)

    assert seen, "the resumed mission never drove"
    assert {index for index, _ in seen} == {1}  # not waypoint 0
    assert not any(blade for _, blade in seen)  # transit leg: blade stays off
    assert tractor.blade_pto.state is False

    # Back on the path at the saved waypoint: the blade follows the waypoints again.
    nav.navigation_state.current_position = Position(latitude=40.0005, longitude=-75.0005)
    seen.clear()
    for _ in range(80):  # the blade comes back after a second of motion, not with it
        await asyncio.sleep(0.05)
        if any(index == 2 and blade for index, blade in seen):
            break
    assert any(index == 2 and blade for index, blade in seen)
    first = next(blade for index, blade in seen if index == 2)
    assert first is False  # never in the tick the levers move again


async def test_resume_is_refused_without_a_saved_boundary(paused, tmp_path, monkeypatch):
    missions, mission, _nav, _tractor = paused
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))  # nothing saved
    with pytest.raises(ValueError, match="boundary"):
        await missions.resume_mission(mission.id)
    assert missions.mission_statuses[mission.id].status == "paused"
    assert mission.id not in missions.mission_tasks


async def test_resume_reads_the_map_the_maps_route_saves(paused, tmp_path, monkeypatch, client):
    """Zones saved through the real route are the ones the transit check uses."""
    missions, mission, nav, _tractor = paused
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    yard = _zone("yard", "boundary", YARD)
    saved = await client.put("/api/v2/map/configuration", json={"zones": [yard]})
    assert saved.status_code == 200, saved.text

    nav.navigation_state.current_position = Position(latitude=40.002, longitude=-75.0005)
    with pytest.raises(ValueError, match="boundary"):  # the mower is outside the saved yard
        await missions.resume_mission(mission.id)

    # The route also stores the legacy ``exclusion_zones`` section, whose coordinate
    # order is not defined: its presence must stop a resume, not be skipped.
    legacy = {"zones": [yard], "exclusion_zones": [{"name": "pond", "coordinates": POND}]}
    assert (await client.put("/api/v2/map/configuration", json=legacy)).status_code == 200
    nav.navigation_state.current_position = Position(latitude=40.0, longitude=-75.0)
    with pytest.raises(ValueError, match="could not be run"):
        await missions.resume_mission(mission.id)

    assert (
        await client.put("/api/v2/map/configuration", json={"zones": [yard]})
    ).status_code == 200
    await missions.resume_mission(mission.id)
    assert missions.mission_statuses[mission.id].status == "running"


@pytest.mark.parametrize(
    "config",
    [
        {"zones": [_zone("yard", "boundary", YARD)], "exclusion_zones": [{"coordinates": POND}]},
        {"zones": [_zone("yard", "boundary", YARD)], "boundaries": [{"coordinates": YARD}]},
        {"zones": [_zone("yard", "boundary", YARD), _zone("pond", "exclusion", POND[:2])]},
        "not json at all",
    ],
)
async def test_resume_is_refused_when_a_saved_zone_cannot_be_read(
    paused, tmp_path, monkeypatch, config
):
    """A zone the check cannot parse must stop the resume, never be skipped."""
    missions, mission, _nav, _tractor = paused
    text = config if isinstance(config, str) else json.dumps(config)
    (tmp_path / "map_configuration_v2.json").write_text(text)
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="could not be run"):
        await missions.resume_mission(mission.id)
    assert missions.mission_statuses[mission.id].status == "paused"


@pytest.mark.parametrize(
    "position,match",
    [
        (Position(latitude=40.002, longitude=-75.0005), "boundary"),  # mower outside the yard
        (Position(latitude=40.0006, longitude=-74.998), "boundary"),
        (Position(latitude=40.0006, longitude=-74.9991), "exclusion"),  # pond in the way
        (None, "position"),
    ],
)
async def test_resume_is_refused_when_the_transit_is_not_clear(paused, yard, position, match):
    missions, mission, nav, tractor = paused
    nav.navigation_state.current_position = position
    with pytest.raises(ValueError, match=match):
        await missions.resume_mission(mission.id)
    assert missions.mission_statuses[mission.id].status == "paused"
    assert mission.id not in missions.mission_tasks
    assert tractor.left_lever.value == 0.0


async def test_resume_never_runs_two_drive_tasks(paused, yard):
    missions, mission, _nav, _tractor = paused
    still_stopping = asyncio.create_task(asyncio.sleep(5))
    missions.mission_tasks[mission.id] = still_stopping
    with pytest.raises(ValueError, match="still stopping"):
        await missions.resume_mission(mission.id)
    assert missions.mission_tasks[mission.id] is still_stopping
    still_stopping.cancel()


async def test_pause_saves_the_waypoint_too(paused, yard):
    missions, mission, nav, _tractor = paused
    status = missions.mission_statuses[mission.id]
    status.status = "running"
    nav.navigation_state.current_waypoint_index = 2
    await missions.pause_mission(mission.id)
    assert status.current_waypoint_index == 2


# ------------------------------ 7: debug routes ------------------------------


@pytest.mark.parametrize(
    "path,body",
    [
        ("/api/v2/debug/sensors/inject-tilt", {"roll_deg": 45.0}),
        ("/api/v2/debug/sensors/inject-tof", {"position": "left", "distance_m": 0.05}),
    ],
)
async def test_debug_injection_is_sim_only(client, monkeypatch, path, body):
    monkeypatch.setattr(sensors_router, "_debug_overrides", {})
    monkeypatch.setenv("SIM_MODE", "0")
    resp = await client.post(path, json=body)
    assert resp.status_code == 404
    assert not estop_active() and sensors_router._debug_overrides == {}

    monkeypatch.setenv("SIM_MODE", "1")
    assert (await client.post(path, json=body)).status_code == 200
    assert estop_active()


# --------------------------- 9: controller link ---------------------------


class _Clock:
    ms = 0

    def __call__(self) -> int:
        return self.ms


IDENTITY = {"hostname": "h", "board_model": None, "version": None, "commit": None}
REAL = {
    "local": {"role": "primary", "name": "pi5", "address": "127.0.0.1"},
    "peer": {"name": "alta", "address": "127.0.0.1"},
    "heartbeat": {"transport": "ethernet", "port": 47999},
}


@pytest.fixture
def link(monkeypatch):
    clock = _Clock()
    svc = ControllerLinkService(config={}, sim=True, clock_ms=clock, identity=IDENTITY)
    monkeypatch.setattr(link_module, "_controller_link_service", svc)
    return svc, clock


def _latch_by_blip(svc: ControllerLinkService, clock: _Clock) -> None:
    for clock.ms in (0, 200, 400):
        svc.status()
    svc.sim_peer_silent = True
    clock.ms = 1200  # one 600 ms gap
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED


async def test_rearm_route_clears_the_display_latch_once_the_peer_is_back(client, link):
    svc, clock = link
    _latch_by_blip(svc, clock)

    refused = await client.post("/api/v2/controllers/rearm", json={"operator_confirmed": True})
    assert refused.status_code == 409 and "peer" in refused.json()["detail"]  # still lost
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED

    svc.sim_peer_silent = False
    for clock.ms in (1400, 1600, 1800):
        svc.status()
    assert svc.status().failover.state is FailoverState.FAULT_LATCHED  # never by itself

    unconfirmed = await client.post("/api/v2/controllers/rearm", json={"operator_confirmed": False})
    assert unconfirmed.status_code == 400
    ok = await client.post("/api/v2/controllers/rearm", json={"operator_confirmed": True})
    assert ok.status_code == 200
    assert ok.json()["failover"]["state"] == "peer_validated"
    assert ok.json()["authority"] == "observe" and ok.json()["failover"]["action_taken"] == "none"


async def test_rearm_route_with_nothing_latched_and_not_configured(client, link, monkeypatch):
    svc, clock = link
    for clock.ms in (0, 200, 400):
        svc.status()
    resp = await client.post("/api/v2/controllers/rearm", json={"operator_confirmed": True})
    assert resp.status_code == 200 and resp.json()["failover"]["rearm_required"] is False

    bare = ControllerLinkService(config={}, sim=False, identity=IDENTITY)
    monkeypatch.setattr(link_module, "_controller_link_service", bare)
    resp = await client.post("/api/v2/controllers/rearm", json={"operator_confirmed": True})
    assert resp.status_code == 409 and "not configured" in resp.json()["detail"]


async def test_a_failed_bind_is_retried_with_backoff(monkeypatch):
    svc = ControllerLinkService(config=REAL, sim=False, key=b"k", identity=IDENTITY)
    svc.bind_retry_s = 0.01
    attempts = []

    class _Udp:
        def sendto(self, data, addr):
            pass

        def close(self):
            pass

    async def flaky(self, factory, local_addr=None, **kw):
        attempts.append(local_addr)
        if len(attempts) < 3:
            raise OSError(99, "Cannot assign requested address")  # interface not up yet
        return _Udp(), factory()

    monkeypatch.setattr(asyncio.get_running_loop().__class__, "create_datagram_endpoint", flaky)
    await svc.start()
    assert svc._udp is None and "cannot bind" in (svc._error or "")
    for _ in range(100):
        await asyncio.sleep(0.01)
        if svc._udp is not None:
            break
    assert len(attempts) == 3 and svc._udp is not None and svc._send is not None
    await svc.stop()
    assert svc._task is None


# ------------------------------- 10: INA3221 -------------------------------


class _Ina:
    """An INA3221 driver stand-in: answers once, then the bus read fails."""

    def __init__(self) -> None:
        self.last_read_ok = False
        self._last_power: dict | None = None
        self._last_read_ts: float | None = None
        self.fail = False

    async def read_power(self):
        if self.fail:  # the real driver hands back its last value on a failed read
            self.last_read_ok = False
            return self._last_power
        self.last_read_ok = True
        self._last_power = {"battery_voltage": 12.4, "battery_current_amps": -3.0}
        self._last_read_ts = (datetime.now(UTC) - timedelta(seconds=1)).timestamp()
        return self._last_power


async def test_failed_read_keeps_its_timestamp_and_is_marked_stale():
    power = PowerSensorInterface.__new__(PowerSensorInterface)
    power.status = SensorStatus.ONLINE
    power.last_reading = None
    power._ina_driver = _Ina()

    good = await power.read_power()
    assert good.stale is False and good.battery_voltage == 12.4
    taken_at = good.timestamp
    assert (datetime.now(UTC) - taken_at).total_seconds() >= 1.0  # the driver's read time

    power._ina_driver.fail = True
    await asyncio.sleep(0.05)
    for _ in range(3):
        stale = await power.read_power()
    assert stale.stale is True
    assert stale.timestamp == taken_at  # not re-stamped as fresh
    assert stale.battery_voltage == 12.4  # still the last known value, flagged

    channels = controllers_router.power_channels(type("M", (), {"power": power})(), False)
    battery = next(c for c in channels.channels if c.role == "battery")
    assert battery.state == "unavailable" and battery.voltage_v is None
    assert "failed" in battery.detail

    power._ina_driver.fail = False
    fresh = await power.read_power()
    assert fresh.stale is False and fresh.timestamp > taken_at


async def test_real_driver_reports_a_failed_read(monkeypatch):
    from backend.src.drivers.sensors import ina3221_driver

    monkeypatch.setattr(ina3221_driver, "is_simulation_mode", lambda: False)
    monkeypatch.delenv("SIM_MODE", raising=False)
    driver = ina3221_driver.INA3221Driver({"bus": 250})  # no such bus: every read fails
    driver.initialized = True
    driver._last_power = {"battery_voltage": 12.0}
    driver._last_read_ts = 123.0
    assert await driver.read_power() == {"battery_voltage": 12.0}
    assert driver.last_read_ok is False and driver._last_read_ts == 123.0
