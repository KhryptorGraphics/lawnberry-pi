"""A PCA9685 stand-in whose write really suspends (review 2).

The SIM PCA9685 write returns without yielding, which hides interleavings.
Tests that depend on timing use this bus.
"""

import asyncio

from _tractor_fakes import alta_heard

LEFT, THROTTLE, RIGHT = 0, 1, 2
SAFE_US = {LEFT: 1500, RIGHT: 1500, THROTTLE: 1000}


class YieldingBus:
    """A PCA9685 stand-in whose write suspends twice and records every pulse that landed."""

    def __init__(self, svc):
        self.svc = svc
        self.writes: list[tuple[int, int]] = []
        self.fail: set[int] = set()
        self.on_write = None  # optional hook(channel, us), called before the first yield
        svc._pca9685.set_pwm_us = self.set_pwm_us

    async def set_pwm_us(self, channel: int, us: int) -> None:
        if self.on_write is not None:
            self.on_write(channel, us)
        await asyncio.sleep(0)
        if channel in self.fail:
            raise OSError(f"i2c fault on channel {channel}")
        await asyncio.sleep(0)
        self.writes.append((channel, us))  # only a pulse that landed

    def last(self) -> dict[int, int]:
        return dict(self.writes)  # later writes win

    async def assert_safe(self, settle_s: float = 0.5) -> None:
        """Levers neutral, throttle idle, PTO off: now, and still after ``settle_s``."""
        for _ in range(2):
            assert self.last() == SAFE_US, f"last pulses {self.last()}"
            assert self.svc.blade_pto.state is False and self.svc.state.blade_engaged is False
            st = self.svc.state
            assert (st.left_lever, st.right_lever, st.throttle) == (0.0, 0.0, 0.0)
            mark = len(self.writes)
            await asyncio.sleep(settle_s)
            late = [w for w in self.writes[mark:] if SAFE_US[w[0]] != w[1]]
            assert late == [], f"non-safe writes after the stop: {late}"


async def settled(*tasks, timeout: float = 10.0) -> None:
    """Wait until each drive task has ended (its safe stop included); fail if one does not.

    A loop that pauses itself marks the mission paused BEFORE its safe stop has landed
    (``pause_for`` then ``safe_stop``, by design: ``MissionService._settle`` waits for the
    task the same way). A check of the bus right after the status flips raced that stop.
    """
    live = {t for t in tasks if t is not None and not t.done()}
    if live:
        _, pending = await asyncio.wait(live, timeout=timeout)
        assert not pending, f"{len(pending)} drive task(s) never finished their stop"


async def finish(*tasks, timeout: float = 10.0) -> None:
    """Teardown: cancel what a test left running and wait for it, so no task outlives its
    rig. A cancelled drive loop still runs its safe stop; on the session event loop it used
    to do so during the NEXT test, on whatever tractor that test had patched in."""
    live = {t for t in tasks if t is not None and not t.done()}
    for task in live:
        task.cancel()
    if live:
        await asyncio.wait(live, timeout=timeout)


# ------------------- review 3: a bus that stalls, a sensor feed -------------------

import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

# 1500 us / 1000 us at 50 Hz in the PCA9685's 4096 ticks.
SAFE_TICKS = {LEFT: 307, RIGHT: 307, THROTTLE: 205}


class StallingChip:
    """A fake ``smbus2`` under the REAL ``PCA9685Driver`` (its one writer thread).

    Records every pulse that landed, in order, and can make the next write
    stall: the SIM bus and ``YieldingBus`` never do, which hid review 3's defects.
    """

    def __init__(self) -> None:
        self.landed: list[tuple[float, int, int]] = []  # (monotonic, channel, off ticks)
        self.write_s = 0.0  # every write takes this long
        self._stall: threading.Event | None = None
        self._events: list[threading.Event] = []
        self._lock = threading.Lock()

    def install(self, monkeypatch) -> "StallingChip":
        chip = self

        class _SMBus:
            def __init__(self, bus):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write_byte_data(self, *args):
                pass

            def write_i2c_block_data(self, addr, reg, data):
                with chip._lock:
                    stall, chip._stall = chip._stall, None
                if stall is not None:
                    stall.wait()
                if chip.write_s:
                    time.sleep(chip.write_s)
                chip.landed.append((time.monotonic(), (reg - 0x06) // 4, data[2] | data[3] << 8))

        module = types.ModuleType("smbus2")
        module.SMBus = _SMBus
        monkeypatch.setitem(sys.modules, "smbus2", module)
        return self

    def stall(self, seconds: float | None = None) -> threading.Event:
        """The next write blocks until the returned event is set (after ``seconds`` if given)."""
        event = threading.Event()
        self._events.append(event)
        self._stall = event
        if seconds is not None:
            timer = threading.Timer(seconds, event.set)
            timer.daemon = True
            timer.start()
        return event

    def release(self) -> None:
        for event in self._events:
            event.set()

    def last(self) -> dict[int, int]:
        return {channel: ticks for _, channel, ticks in list(self.landed)}

    def since(self, mark: float) -> list[tuple[int, int]]:
        return [(channel, ticks) for t, channel, ticks in list(self.landed) if t >= mark]


def stalling_service(monkeypatch):
    """A real tractor service on the real driver over a ``StallingChip``: (service, chip)."""
    from backend.src.services import tractor_service as tractor_module

    chip = StallingChip().install(monkeypatch)
    svc = alta_heard(tractor_module.TractorControlService(config={"enabled": True}))
    svc._pca9685._hw_ok = True
    svc._state.engine = tractor_module.EngineState.RUNNING
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    svc.authorize()
    return svc, chip


def retire(svc, chip: StallingChip) -> None:
    """End of a test: let the stalled writer finish and make the service inert.

    The driver imports ``smbus2`` per write, so a write left queued here would
    land on the NEXT test's chip.
    """
    svc._pca9685._hw_ok = False  # later writes are no-ops (and confirm a pending stop)
    chip.release()
    deadline = time.monotonic() + 2.0
    while svc._pca9685._queued and time.monotonic() < deadline:
        time.sleep(0.01)


class SensorFeed:
    """Feeds ``NavigationService.update_navigation_state`` like the telemetry loop does.

    Tests switch ``gps`` / ``imu`` off to lose the position or the heading: the
    service must notice by itself that the samples stopped.
    """

    def __init__(self, nav, period_s: float = 0.02) -> None:
        self.nav = nav
        self.period_s = period_s
        self.gps = self.imu = True
        self.lat, self.lon, self.yaw = 40.0, -75.0, 0.0
        self.correction_age_s: float | None = 1.0  # GGA field 13; a healthy fix reports one
        self._task: asyncio.Task | None = None

    async def tick(self) -> None:
        from backend.src.models import SensorData
        from backend.src.models.sensor_data import GpsReading, ImuReading

        await self.nav.update_navigation_state(
            SensorData(
                # RTK fixed: autonomous motion accepts no other fix type by default.
                gps=GpsReading(
                    latitude=self.lat,
                    longitude=self.lon,
                    rtk_status="RTK_FIXED",
                    correction_age_s=self.correction_age_s,
                )
                if self.gps
                else None,
                imu=ImuReading(yaw=self.yaw) if self.imu else None,
            )
        )

    async def _run(self) -> None:
        while True:
            await self.tick()
            await asyncio.sleep(self.period_s)

    async def start(self) -> "SensorFeed":
        await self.tick()
        self._task = asyncio.create_task(self._run())
        return self

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
