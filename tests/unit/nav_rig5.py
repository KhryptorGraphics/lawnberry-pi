"""Review 5's closed-loop rig: a compass-convention plant behind the REAL sensor feed.

Ported from ``temp/review5/harness.py``. The plant's heading is clockwise from north and
its turn rate is ``(v_left - v_right) / track`` clockwise-positive: a faster LEFT wheel
turns the machine RIGHT because of the geometry. Every sample reaches navigation through
``update_navigation_state``; nothing here assigns a heading or a position. Time moves only
when a navigation loop sleeps (a fake clock), and the wheels follow the levers with a
first-order lag ``tau``. SIM only: never driven.
"""

import asyncio
import json
import math
import random
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from _tractor_fakes import alta_heard
from yielding_bus import YieldingBus

from backend.src.models import SensorData
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.mower_outline import MowerOutline
from backend.src.services import mission_service as mission_module
from backend.src.services import navigation_ai as nav_ai_module
from backend.src.services import navigation_mission as nav_mission_module
from backend.src.services import navigation_service as nav_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import MissionService
from backend.src.services.navigation_service import NavigationService
from backend.src.services.tractor_service import TractorControlService

LAT0, LON0 = 40.0, -75.0
M_LAT = math.pi / 180.0 * 6_371_000.0
M_LON = M_LAT * math.cos(math.radians(LAT0))
EPOCH = datetime(2026, 11, 23, tzinfo=UTC)
VMAX, TRACK = 0.8, 1.0  # m/s at lever 1.0 (NavigationService.max_speed); wheel track, m
_GPS = {  # gps_mode -> (rtk_status, accuracy, accuracy_source, correction_age_s)
    "fixed": ("RTK_FIXED", 0.03, "assumed_rtk", 1.0),  # a receiver on live corrections: ~1 s
    "float": ("RTK_FLOAT", 0.2, "assumed_rtk", 1.0),
    "single": ("GPS_FIX", None, "unknown", None),  # no corrections, so no age
}


def ll(e: float, n: float) -> tuple[float, float]:
    """(lat, lon) of a point ``e`` metres east and ``n`` metres north of the origin."""
    return LAT0 + n / M_LAT, LON0 + e / M_LON


def en(lat: float, lon: float) -> tuple[float, float]:
    return (lon - LON0) * M_LON, (lat - LAT0) * M_LAT


def rect(e0: float, n0: float, e1: float, n1: float) -> list[tuple[float, float]]:
    return [(e0, n0), (e1, n0), (e1, n1), (e0, n1)]


def write_map(tmp, boundaries, exclusions=()) -> None:
    """Save boundary and exclusion rings ([(east, north)]) as the operator's map."""

    def zone(zone_id, kind, pts):
        coords = [[LON0 + e / M_LON, LAT0 + n / M_LAT] for e, n in pts]
        return {"zone_id": zone_id, "zone_type": kind, "geometry": {"coordinates": [coords]}}

    zones = [zone(f"b{i}", "boundary", b) for i, b in enumerate(boundaries)]
    zones += [zone(f"x{i}", "exclusion", x) for i, x in enumerate(exclusions)]
    (tmp / "map_configuration_v2.json").write_text(json.dumps({"zones": zones}))


def save_home(tmp, e: float, n: float) -> None:
    """Put Home at (east, north) on the saved map, the way the map page saves it."""
    path = tmp / "map_configuration_v2.json"
    config, (lat, lon) = json.loads(path.read_text()), ll(e, n)
    zones = [z for z in config["zones"] if z["zone_type"] != "home"]
    point = {"type": "Point", "coordinates": [lon, lat]}
    config["zones"] = [*zones, {"zone_id": "home", "zone_type": "home", "geometry": point}]
    position = {"latitude": lat, "longitude": lon}
    config["markers"] = [
        {"marker_id": "home", "marker_type": "home", "is_home": True, "position": position}
    ]
    path.write_text(json.dumps(config))


class Plant:
    """A twin-lever mower and the sensors that observe it.

    ``e``, ``n`` is the point it turns about. The GPS antenna sits ``antenna_fwd`` metres
    ahead of it (negative: behind) and ``antenna_right`` beside it, so it swings when the
    mower pivots. ``gps_period``: seconds between two fixes (0: one with every IMU sample).
    ``vmax`` and ``track`` are the real ones, whatever the software takes them to be.
    """

    def __init__(
        self,
        nav,
        tractor,
        e=0.0,
        n=0.0,
        heading=0.0,
        imu="absolute",
        tau=0.0,
        antenna_fwd=0.0,
        antenna_right=0.0,
        gps_period=0.0,
        vmax=VMAX,
        track=TRACK,
    ):
        self.nav, self.tractor = nav, tractor
        self.antenna_fwd, self.antenna_right = antenna_fwd, antenna_right
        self.gps_period, self._gps_due = gps_period, 0.0
        self.vmax, self.track = vmax, track
        self.t = 1000.0
        self.e, self.n, self.h = e, n, math.radians(heading)  # h: clockwise from north
        self.imu = imu  # absolute | relative | off
        self.gps_mode = "fixed"  # fixed | float | single | nofix | none | nmea_fixed | nmea_nofix
        self.on_tick = None
        self.rel_sign, self.rel_zero, self.imu_err, self.drift_dps = -1, 37.0, 0.0, 0.0
        self.tau, self.vl, self.vr = tau, 0.0, 0.0
        self.noise, self._rng = 0.0, random.Random(5)  # 1-sigma metres of white GPS noise
        self.log: list[tuple] = []  # (t, e, n, left lever, right lever, blade)
        self._asm = None

    @property
    def heading_deg(self) -> float:
        return math.degrees(self.h) % 360

    def physics(self, dt: float) -> None:
        st = self.tractor.state
        cl, cr = st.left_lever * self.vmax, st.right_lever * self.vmax
        steps = max(1, round(dt / 0.02))
        h = dt / steps
        for _ in range(steps):
            if self.tau > 0:
                a = h / (self.tau + h)
                self.vl += a * (cl - self.vl)
                self.vr += a * (cr - self.vr)
            else:
                self.vl, self.vr = cl, cr
            v = (self.vl + self.vr) / 2
            self.e += v * math.sin(self.h) * h
            self.n += v * math.cos(self.h) * h
            self.h += (self.vl - self.vr) / self.track * h  # left faster -> clockwise (right)
        self.imu_err += self.drift_dps * dt

    async def advance_by(self, dt: float) -> None:
        self.physics(dt)
        self.t += dt
        if self.on_tick:
            self.on_tick(self)
        st = self.tractor.state
        self.log.append((self.t, self.e, self.n, st.left_lever, st.right_lever, st.blade_engaged))
        stamp = EPOCH + timedelta(seconds=self.t)
        sin, cos = math.sin(self.h), math.cos(self.h)
        e = self.e + self.antenna_fwd * sin + self.antenna_right * cos
        n = self.n + self.antenna_fwd * cos - self.antenna_right * sin
        lat, lon = ll(
            e + self._rng.gauss(0, self.noise) if self.noise else e,
            n + self._rng.gauss(0, self.noise) if self.noise else n,
        )
        gps = None
        mode = self.gps_mode
        if self.t < self._gps_due - 1e-6:
            mode = "none"
        else:
            self._gps_due = max(self._gps_due + self.gps_period, self.t)
        if mode in ("nmea_fixed", "nmea_nofix"):
            gps = self.nmea_reading(lat, lon, 4 if mode == "nmea_fixed" else 0)
        elif mode in _GPS:
            rtk, accuracy, source, correction_age = _GPS[mode]
            gps = GpsReading(
                latitude=lat,
                longitude=lon,
                accuracy=accuracy,
                accuracy_source=source,
                rtk_status=rtk,
                correction_age_s=correction_age,
                timestamp=stamp,
            )
        elif mode == "nofix":  # what nmea_feed publishes for GGA quality 0
            gps = GpsReading(accuracy_source="unknown", rtk_status="NO_FIX", timestamp=stamp)
        imu = None
        if self.imu == "absolute":  # imu_err: degrees the reported yaw is off by
            imu = ImuReading(yaw=(self.heading_deg + self.imu_err) % 360.0, timestamp=stamp)
        elif self.imu == "relative":
            seen = self.heading_deg + self.imu_err
            yaw = (self.rel_sign * seen + self.rel_zero + 180.0) % 360.0 - 180.0
            imu = ImuReading(yaw_relative=yaw, heading_reference="power_on", timestamp=stamp)
        await self.nav.update_navigation_state(SensorData(gps=gps, imu=imu))

    def nmea_reading(self, lat: float, lon: float, quality: int):
        """A real GGA + RMC pair through the real EpochAssembler, as nmea_feed does."""
        from backend.src.drivers.sensors.nmea_feed import EpochAssembler
        from backend.src.models.sensor_data import GpsMode

        if self._asm is None:
            self._asm = EpochAssembler(GpsMode.LC29H_UART)
        hh = int(self.t) % 86400
        utc = f"{hh // 3600:02d}{(hh // 60) % 60:02d}{hh % 60:02d}.{int((self.t % 1) * 100):02d}"

        def dm(value: float, width: int) -> str:
            deg = int(abs(value))
            return f"{deg:0{width}d}{(abs(value) - deg) * 60:09.6f}"

        if quality:
            la = dm(lat, 2) + "," + ("N" if lat >= 0 else "S")
            lo = dm(lon, 3) + "," + ("E" if lon >= 0 else "W")
            # Field 13 is the age of the corrections, 14 the base station: an RTK fix has both.
            gga = f"$GNGGA,{utc},{la},{lo},{quality},24,0.6,10.0,M,0.0,M,1.0,0000"
            rmc = f"$GNRMC,{utc},A,{la},{lo},0.0,0.0,231126,,,A"
        else:
            gga = f"$GNGGA,{utc},,,,,0,00,99.99,,,,,,"
            rmc = f"$GNRMC,{utc},V,,,,,,,231126,,,N"
        out = self._asm.feed(gga)
        return self._asm.feed(rmc) or out

    async def idle(self, seconds: float) -> None:
        for _ in range(round(seconds / 0.2)):
            await self.advance_by(0.2)

    async def coast(self, seconds: float) -> None:
        """Let a stop land and the lagging wheels run down: time AND the event loop move."""
        for _ in range(100):
            await asyncio.sleep(0)
        for _ in range(round(seconds / 0.1)):
            await self.advance_by(0.1)
            await asyncio.sleep(0)

    async def hand_drive(self, seconds: float, left: float, right: float) -> None:
        await self.tractor.set_levers(left, right)
        await self.idle(seconds)
        await self.tractor.set_levers(0.0, 0.0)
        await self.advance_by(0.2)

    async def learn_heading(self) -> None:
        """What the operator does first on a relative IMU: straight, a pivot, straight."""
        await self.idle(1.0)
        await self.hand_drive(6.0, 0.5, 0.5)
        await self.hand_drive(1.1, 0.6, -0.6)
        await self.hand_drive(8.0, 0.5, 0.5)
        await self.idle(1.0)


def build(
    monkeypatch, tmp_path, boundaries, exclusions=(), outline=False, **plant_kw
) -> SimpleNamespace:
    """Real navigation, mission and tractor services around a Plant, on a fake clock.

    The default mower is a point with a 0.6 m cut in rows 0.54 m apart, so tests of other rules
    get by with small yards. ``outline=True`` is the real machine (``nav/mower_outline.py``).
    """
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path / "no-config"))  # code defaults
    if not outline:
        monkeypatch.setattr(MowerOutline, "reach_m", 0.0)
        monkeypatch.setattr(MowerOutline, "swing_m", 0.0)
        monkeypatch.setattr(MowerOutline, "cutting_width_m", 0.6)
        monkeypatch.setattr(MowerOutline, "pass_spacing_m", 0.54)
    write_map(tmp_path, boundaries, exclusions)
    tractor = alta_heard(TractorControlService(config={"enabled": True}))
    bus = YieldingBus(tractor)
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = tractor_module.EngineState.RUNNING
    nav = NavigationService()
    plant = Plant(nav, tractor, **plant_kw)
    nav._clock = lambda: plant.t

    class _Shim:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(delay, *args):
            await plant.advance_by(delay)
            await asyncio.sleep(0)

    for module in (nav_module, nav_mission_module, nav_ai_module):
        monkeypatch.setattr(module, "asyncio", _Shim())
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)
    return SimpleNamespace(nav=nav, tractor=tractor, bus=bus, missions=missions, plant=plant)


async def until(predicate, plant: Plant, sim_seconds: float) -> bool:
    """Let the loops run until ``predicate()`` or ``sim_seconds`` of simulated time."""
    end = plant.t + sim_seconds
    for _ in range(400_000):
        if predicate():
            return True
        if plant.t >= end:
            return False
        await asyncio.sleep(0)
    return False
