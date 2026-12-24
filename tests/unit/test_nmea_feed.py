"""The GPS feed has one reader and hands out complete, GGA-anchored fixes.

The fault this pins: a read that stopped at the first sentence with a position
returned the RMC alone (no fix quality, no satellites) every other call.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections import deque
from functools import reduce

import pytest

from backend.src.drivers.sensors import gps_driver, nmea_feed
from backend.src.drivers.sensors.gps_driver import GPSDriver
from backend.src.drivers.sensors.nmea_feed import EpochAssembler, NmeaFeed, nmea_checksum_ok
from backend.src.models.sensor_data import GpsMode


def nmea(body: str) -> str:
    return f"${body}*{reduce(lambda a, b: a ^ b, body.encode(), 0):02X}"


def epoch(utc: str, quality: int = 4, sats: int = 28, rmc: bool = True) -> list[str]:
    """One second of the LC29H's output, in the order the Pi's feed sends it."""
    pos = "3117.37793,N,09238.17055,W"
    out = [nmea(f"GNGGA,{utc},{pos},{quality},{sats},0.60,31.3,M,-25.0,M,1.0,0000")]
    if rmc:
        out.append(nmea(f"GNRMC,{utc},A,{pos},0.02,0.00,221126,,,R,V"))
    out += [
        nmea(f"GNGLL,{pos},{utc},A,R"),
        nmea("GNVTG,0.00,T,,M,0.02,N,0.04,K,R"),
        nmea("GNGSA,A,3,05,13,14,15,18,23,24,30,,,,,1.1,0.6,0.9,1"),
        nmea("GPGSV,3,1,12,05,45,060,45,13,70,300,47,14,30,120,40,15,50,200,44,1"),
    ]
    return out


class FakePort:
    def __init__(self, lines=()):
        self.lines = deque(lines)
        self.closed = False
        self.error: Exception | None = None

    def readline(self, size=-1):
        if self.error is not None:
            raise self.error
        return (self.lines.popleft() + "\r\n").encode() if self.lines else b""

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make_feed(ports, clock=None, fallback=None):
    ports = deque(ports)
    return NmeaFeed(
        lambda: ports.popleft() if ports else None,
        GpsMode.LC29H_UART,
        fallback=fallback,
        diag=lambda reason, msg: None,
        clock=clock or Clock(),
    )


def pump(feed: NmeaFeed, port: FakePort) -> None:
    feed._step()  # opens the port
    while port.lines:
        feed._step()


def is_complete(r) -> bool:
    return (
        r is not None
        and r.rtk_status == "RTK_FIXED"
        and r.satellites == 28
        and r.accuracy == pytest.approx(0.03)
        and r.latitude == pytest.approx(31.2896322, abs=1e-6)
        and r.longitude == pytest.approx(-92.6361758, abs=1e-6)
        and r.speed is not None
    )


# ------------------------------ checksum ------------------------------


def test_checksum_accepts_a_valid_sentence_and_rejects_a_damaged_one():
    good = nmea("GNGGA,175426.000,3117.37793,N,09238.17055,W,4,28,0.60,31.3,M,-25.0,M,1.0,0000")
    assert nmea_checksum_ok(good)
    assert not nmea_checksum_ok(good.replace("3117", "3118"))
    assert not nmea_checksum_ok(good[:-3])  # truncated: no checksum
    assert not nmea_checksum_ok("garbage")
    assert not nmea_checksum_ok("$GNGGA*ZZ")


# ------------------------------ assembling ------------------------------


def test_an_epoch_is_published_once_its_gga_and_rmc_are_both_in_whatever_the_order():
    for order in ((0, 1), (1, 0)):
        asm = EpochAssembler(GpsMode.LC29H_UART)
        pair = epoch("175426.000")[:2]
        assert asm.feed(pair[order[0]]) is None  # one sentence alone is never a fix
        assert is_complete(asm.feed(pair[order[1]]))


def test_an_rmc_alone_is_never_published():
    asm = EpochAssembler(GpsMode.LC29H_UART)
    for t in ("175426.000", "175427.000", "175428.000"):
        rmc = epoch(t)[1]
        assert asm.feed(rmc) is None


def test_a_receiver_that_sends_no_rmc_gets_its_gga_published_at_the_next_epoch():
    asm = EpochAssembler(GpsMode.NEO8M_UART)
    assert asm.feed(epoch("175426.000", rmc=False)[0]) is None
    fix = asm.feed(epoch("175427.000", rmc=False)[0])
    assert fix is not None and fix.rtk_status == "RTK_FIXED" and fix.satellites == 28
    assert fix.speed is None  # no RMC: no speed, not a made-up zero


def test_rtk_status_comes_from_the_gga_quality_of_that_epoch():
    asm = EpochAssembler(GpsMode.LC29H_UART)
    seen = []
    for t, q in (("000001.000", 4), ("000002.000", 5), ("000003.000", 1), ("000004.000", 2)):
        gga, rmc = epoch(t, quality=q)[:2]
        asm.feed(gga)
        seen.append(asm.feed(rmc).rtk_status)
    assert seen == ["RTK_FIXED", "RTK_FLOAT", "GPS_FIX", "DGPS"]


def test_no_fix_is_reported_as_no_fix_without_a_position():
    asm = EpochAssembler(GpsMode.LC29H_UART)
    gga, rmc = epoch("175426.000", quality=0, sats=3)[:2]
    asm.feed(gga)
    fix = asm.feed(rmc)
    assert fix.rtk_status == "NO_FIX" and fix.satellites == 3
    assert fix.latitude is None and fix.longitude is None and fix.accuracy is None


def test_a_gst_of_the_same_epoch_sets_the_accuracy():
    asm = EpochAssembler(GpsMode.F9P_USB)
    gga, rmc = epoch("175426.000")[:2]
    asm.feed(gga)
    asm.feed(rmc)
    fix = asm.feed(nmea("GNGST,175426.000,0.010,0.020,0.030,0.000,0.012,0.016,0.050"))
    assert fix.accuracy == pytest.approx(0.02)  # sqrt(0.012^2 + 0.016^2), not the 0.03 heuristic
    assert fix.rtk_status == "RTK_FIXED"


# ------------------------------ the feed ------------------------------


def test_sentences_arriving_one_at_a_time_give_one_complete_fix_per_epoch():
    port = FakePort(epoch("175426.000") + epoch("175427.000"))
    feed = make_feed([port])
    fixes = []
    while port.lines:
        feed._step()
        fixes.append(feed.snapshot()[0])
    assert fixes[0] is None  # after the GGA alone there is still nothing to hand out
    assert all(is_complete(f) for f in fixes[1:])


def test_a_corrupt_line_is_counted_and_does_not_blank_the_fix():
    lines = epoch("175426.000")
    damaged = epoch("175427.000")[0].replace(",4,28,", ",0,00,")  # checksum now wrong
    port = FakePort(lines + [damaged, "$GNRMC,garbage", "\x00\xff noise"])
    feed = make_feed([port])
    pump(feed, port)
    fix, _age = feed.snapshot()
    assert is_complete(fix)
    assert feed.rejected == 2


@pytest.mark.parametrize(
    "junk",
    ["\xb5\x62\x01\x07\x5c\x00\x0e\x11", "$GNGGA,175426.000,3117.3"],
    ids=["binary-frame", "cut-sentence"],
)
def test_bytes_in_front_of_a_sentence_cost_it_nothing_and_the_checksum_still_decides(junk):
    gga, rmc = epoch("175426.000")[:2]
    damaged = epoch("175427.000")[0].replace(",4,28,", ",0,00,")  # checksum now wrong
    port = FakePort([junk + gga, rmc, junk + damaged])
    feed = make_feed([port])
    pump(feed, port)
    fix, _age = feed.snapshot()
    assert is_complete(fix)
    assert feed.rejected == 1


def test_a_fix_ages_and_the_driver_stops_handing_it_out_when_stale(monkeypatch):
    clock = Clock()
    port = FakePort(epoch("175426.000"))
    feed = make_feed([port], clock=clock)
    pump(feed, port)
    driver = _real_driver(monkeypatch, feed)

    clock.t += 1.5
    fresh = asyncio.run(driver.read_position())
    assert is_complete(fresh) and fresh.age_s == pytest.approx(1.5)
    assert driver.fix_status() == {"state": "fresh", "age_s": 1.5, "stale": False}

    clock.t += 1.0  # 2.5 s old: past the 2 s threshold
    assert asyncio.run(driver.read_position()) is None
    assert driver.fix_status() == {"state": "stale", "age_s": 2.5, "stale": True}


def test_a_read_error_drops_the_port_and_the_next_port_delivers_again():
    first, second = FakePort(epoch("175426.000")), FakePort(epoch("175430.000", sats=28))
    feed = make_feed([first, second])
    pump(feed, first)
    assert is_complete(feed.snapshot()[0])

    first.error = OSError("socket disconnected")
    with pytest.raises(OSError):
        feed._step()
    feed._drop_port()  # what _run does with that error
    assert first.closed and feed._port is None

    pump(feed, second)
    assert feed.reopens == 2 and is_complete(feed.snapshot()[0])


def test_a_port_that_goes_silent_is_reopened():
    clock = Clock()
    first, second = FakePort(epoch("175426.000")), FakePort(epoch("175440.000"))
    feed = make_feed([first, second], clock=clock)
    pump(feed, first)
    feed._step()  # empty read, still within the silence allowance
    assert feed._port is first
    clock.t += nmea_feed.SILENCE_REOPEN_S + 0.1
    feed._step()  # empty read past it: a half-open feed
    assert first.closed and feed._port is None
    pump(feed, second)
    assert feed._port is second and feed.snapshot()[1] == 0.0


def test_gpsd_is_asked_only_while_no_nmea_port_delivers():
    calls = []
    feed = make_feed([], fallback=lambda: calls.append(1))
    feed._stop.set()  # so the retry wait returns at once
    feed._step()
    assert calls == [1]  # no port: fallback asked

    calls.clear()
    port = FakePort(epoch("175426.000"))
    feed = make_feed([port], fallback=lambda: calls.append(1))
    pump(feed, port)
    assert calls == []  # a delivering port: gpsd never overrides the RTK fix


# ------------------------------ gpsd ------------------------------


class FakeGpsd:
    """A gpsd connection that answers the WATCH with ``reports``, one JSON object per line."""

    def __init__(self, *reports: dict):
        self.data = "".join(json.dumps(r) + "\n" for r in reports).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def settimeout(self, _seconds):
        pass

    def sendall(self, _data):
        pass

    def recv(self, size):
        chunk, self.data = self.data[:size], self.data[size:]
        return chunk


def tpv(**fields) -> dict:
    report = {"class": "TPV", "mode": 3, "time": "2026-12-24T10:00:00.000Z"}
    return {**report, "lat": 31.2896, "lon": -92.6362, **fields}


def ask_gpsd(monkeypatch, driver: GPSDriver, *reports: dict):
    monkeypatch.setattr(gps_driver.socket, "create_connection", lambda *a, **k: FakeGpsd(*reports))
    return driver._read_from_gpsd()


@pytest.mark.parametrize(
    "report",
    [
        tpv(mode=1),
        tpv(mode=0),
        tpv(mode=None),
        tpv(lat=float("nan")),
        tpv(lon=float("inf")),
        tpv(lat=91.0),
        tpv(lon=-181.0),
        tpv(time=None),
        tpv(time="later"),
    ],
    ids=["mode1", "mode0", "no-mode", "nan", "inf", "lat91", "lon181", "no-time", "bad-time"],
)
def test_a_gpsd_report_that_is_not_a_fix_is_no_fix(monkeypatch, report):
    driver = GPSDriver({"mode": GpsMode.LC29H_UART.value})
    assert ask_gpsd(monkeypatch, driver, report) is None


def test_a_gpsd_fix_counts_once_for_each_receiver_time(monkeypatch):
    driver = GPSDriver({"mode": GpsMode.LC29H_UART.value})
    first = ask_gpsd(monkeypatch, driver, tpv(mode=1), tpv(mode=2))  # skips to the fix
    assert (first.latitude, first.longitude) == (31.2896, -92.6362)

    assert ask_gpsd(monkeypatch, driver, tpv()) is None  # the same receiver time again
    assert ask_gpsd(monkeypatch, driver, tpv(time="2026-12-24T09:59:59.000Z")) is None
    later = ask_gpsd(monkeypatch, driver, tpv(time="2026-12-24T10:00:01.000Z", lat=31.2897))
    assert later.latitude == 31.2897


# ------------------------------ the driver ------------------------------


def _real_driver(monkeypatch, feed: NmeaFeed | None = None, port: FakePort | None = None):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.delenv("GPS_STALE_S", raising=False)
    monkeypatch.setattr(gps_driver, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(gps_driver, "FIRST_FIX_WAIT_S", 0.5)
    driver = GPSDriver({"mode": GpsMode.LC29H_UART.value})
    driver.initialized = True
    driver._read_from_gpsd = lambda timeout_sec=0.5: None  # no real gpsd in a unit test
    if feed is not None:
        driver._feed = feed
    if port is not None:
        driver._open_serial = lambda: port
    return driver


@pytest.mark.asyncio
async def test_concurrent_consumers_all_get_a_steady_complete_fix(monkeypatch):
    """Four pollers, a feed trickling one sentence at a time: no partial reading, no blank."""
    port = FakePort()
    driver = _real_driver(monkeypatch, port=port)
    second = _real_driver(monkeypatch, port=port)  # e.g. a health check's own SensorManager
    stop = threading.Event()

    def trickle():
        n = 0
        while not stop.is_set():
            for line in epoch(f"1754{n:02d}.000"):
                port.lines.append(line)
                time.sleep(0.002)
            n += 1

    feeder = threading.Thread(target=trickle, daemon=True)
    feeder.start()
    try:
        results: list = []

        async def consumer(drv):
            for _ in range(25):
                results.append(await drv.read_position())
                await asyncio.sleep(0.004)

        await asyncio.gather(consumer(driver), consumer(driver), consumer(driver), consumer(second))
    finally:
        stop.set()
        feeder.join(timeout=2)
        await driver.stop()
        await second.stop()

    assert driver._feed is None and not gps_driver._FEEDS  # the shared feed was released
    assert len(results) == 100
    assert all(is_complete(r) for r in results), [r for r in results if not is_complete(r)][:3]


@pytest.mark.asyncio
async def test_drivers_for_the_same_port_share_one_reader(monkeypatch):
    port = FakePort(epoch("175426.000"))
    a = _real_driver(monkeypatch, port=port)
    b = _real_driver(monkeypatch, port=port)
    try:
        assert is_complete(await a.read_position())
        assert is_complete(await b.read_position())
        assert a._feed is b._feed and a._feed.users == 2
        assert sum(t.name == "gps-nmea-feed" for t in threading.enumerate()) == 1
    finally:
        await a.stop()
        assert b._feed._thread is not None  # still in use by b
        await b.stop()
    assert not gps_driver._FEEDS


@pytest.mark.asyncio
async def test_a_network_feed_is_shared_by_drivers_of_different_module_types(monkeypatch):
    """A bare SensorManager() defaults to NEO8M; it must not open a second reader."""
    monkeypatch.setenv("GPS_DEVICE", "socket://127.0.0.1:1")
    port = FakePort(epoch("175426.000"))
    hub = _real_driver(monkeypatch, port=port)
    bare = GPSDriver({})
    bare.initialized = True
    try:
        assert is_complete(await hub.read_position())
        other = await bare.read_position()
        assert bare._feed is hub._feed and is_complete(other)
        assert (hub.cfg.mode, other.mode) == (GpsMode.LC29H_UART, GpsMode.NEO8M_UART)
    finally:
        await hub.stop()
        await bare.stop()
    assert not gps_driver._FEEDS


@pytest.mark.asyncio
async def test_a_driver_dropped_without_stop_releases_its_reader(monkeypatch):
    port = FakePort(epoch("175426.000"))
    driver = _real_driver(monkeypatch, port=port)
    assert is_complete(await driver.read_position())
    thread = driver._feed._thread
    del driver  # e.g. a health check's SensorManager going out of scope
    thread.join(timeout=3)
    assert not thread.is_alive() and port.closed and not gps_driver._FEEDS


@pytest.mark.asyncio
async def test_no_port_means_no_reading_and_says_unavailable(monkeypatch):
    driver = _real_driver(monkeypatch)
    driver._open_serial = lambda: None
    monkeypatch.setattr(nmea_feed, "RETRY_S", 0.05)
    try:
        assert await driver.read_position() is None
        assert driver.fix_status() == {"state": "unavailable", "age_s": None, "stale": False}
    finally:
        await driver.stop()


class TcpFeed:
    """A stand-in for the str2str bridge: streams epochs to every client until stopped."""

    def __init__(self):
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(8)
        self.server.settimeout(0.05)
        self.url = f"socket://127.0.0.1:{self.server.getsockname()[1]}"
        self.clients: list[socket.socket] = []
        self.accepted = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        n = 0
        while not self._stop.is_set():
            try:
                conn, _ = self.server.accept()
                self.clients.append(conn)
                self.accepted += 1
            except OSError:
                pass
            n += 1
            data = ("\r\n".join(epoch(f"{n % 86400:06d}.000")) + "\r\n").encode()
            for conn in list(self.clients):
                try:
                    conn.sendall(data)
                except OSError:
                    self.clients.remove(conn)

    def drop_clients(self):
        """What a bridge restart looks like to its clients."""
        for conn in list(self.clients):
            self.clients.remove(conn)
            conn.close()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.drop_clients()
        self.server.close()


@pytest.mark.asyncio
async def test_the_feed_reconnects_when_a_real_tcp_feed_restarts(monkeypatch):
    """The Pi's case: GPS_DEVICE=socket://127.0.0.1:5015 and the bridge is restarted."""
    pytest.importorskip("serial")
    monkeypatch.setattr(nmea_feed, "RETRY_S", 0.05)
    bridge = TcpFeed()
    monkeypatch.setenv("GPS_DEVICE", bridge.url)
    driver = _real_driver(monkeypatch)

    async def next_fix(after=None):
        for _ in range(300):
            reading = await driver.read_position()
            if reading is not None and (after is None or reading.timestamp > after):
                return reading
            await asyncio.sleep(0.02)
        return None

    try:
        first = await next_fix()
        assert is_complete(first)
        connections = bridge.accepted

        bridge.drop_clients()
        for _ in range(300):  # the feed comes back by itself
            if bridge.accepted > connections:
                break
            await asyncio.sleep(0.02)
        assert bridge.accepted > connections
        reopened_at = driver._feed.snapshot()[0].timestamp
        assert is_complete(await next_fix(after=reopened_at))
        assert driver._feed.reopens >= 2
    finally:
        await driver.stop()
        bridge.close()


# ------------------------------------------------- review 4: HDOP is not an accuracy


@pytest.mark.parametrize("quality", [1, 2])
def test_a_non_rtk_fix_without_gst_has_no_accuracy_hdop_is_not_metres(quality):
    asm = EpochAssembler(GpsMode.LC29H_UART)
    gga, rmc = epoch("175426.000", quality=quality)[:2]
    asm.feed(gga)
    fix = asm.feed(rmc)
    assert fix.latitude is not None and fix.hdop == pytest.approx(0.6)
    assert fix.accuracy is None and fix.accuracy_source == "unknown"


def test_the_accuracy_says_where_it_came_from():
    asm = EpochAssembler(GpsMode.LC29H_UART)
    gga, rmc = epoch("000001.000", quality=4)[:2]
    asm.feed(gga)
    fixed = asm.feed(rmc)
    assert fixed.accuracy == pytest.approx(0.03) and fixed.accuracy_source == "assumed_rtk"
    gga, rmc = epoch("000002.000", quality=5)[:2]
    asm.feed(gga)
    assert asm.feed(rmc).accuracy_source == "assumed_rtk"
    gga, rmc = epoch("000003.000", quality=1)[:2]
    asm.feed(gga)
    asm.feed(rmc)
    single = asm.feed(nmea("GNGST,000003.000,0.010,0.020,0.030,0.000,1.2,1.6,0.050"))
    assert single.accuracy == pytest.approx(2.0) and single.accuracy_source == "gst"
