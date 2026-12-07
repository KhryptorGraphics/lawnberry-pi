"""LSM9DS1 (Raspberry Pi Sense HAT) as the IMU: register decoding, the tilt filter, and the
driver's honesty when the chip is absent, wrong or silent.

No hardware: samples are synthetic and the I2C bus is a fake ``smbus2``.
"""

from __future__ import annotations

import math
import struct
import sys
import time
import types

import pytest

from backend.src.drivers.sensors import bno085_driver, lsm9ds1
from backend.src.drivers.sensors.bno085_driver import BNO085Driver, ImuConfig
from backend.src.drivers.sensors.lsm9ds1 import (
    ACCEL_G_PER_LSB,
    GYRO_DPS_PER_LSB,
    ODR_HZ,
    TiltFilter,
    decode,
    tilt_angles,
)
from backend.src.nav.heading_estimator import HeadingConfig, HeadingEstimator, Motion, angle_diff

DT = 1.0 / ODR_HZ
LEVEL = (0.0, 0.0, 1.0)
STILL = (0.0, 0.0, 0.0)


def up_for(roll_deg: float, pitch_deg: float) -> tuple[float, float, float]:
    """What a resting accelerometer reads (in g) at this roll and pitch."""
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    return (-math.sin(p), math.cos(p) * math.sin(r), math.cos(p) * math.cos(r))


def settle(filt: TiltFilter, gyro=STILL, accel=LEVEL, seconds: float = 3.0) -> None:
    for _ in range(round(seconds * ODR_HZ)):
        filt.update(gyro, accel, DT)


# ------------------------------ registers ------------------------------


def test_raw_words_decode_with_the_sensitivities_of_the_configured_ranges():
    gyro = struct.pack("<hhh", 1000, -1000, 0)
    accel = struct.pack("<hhh", 0, 8197, -8197)
    g, a = decode(gyro, accel)
    assert g == pytest.approx((1000 * 0.0175, -1000 * 0.0175, 0.0))  # 500 dps: 17.5 mdps/LSB
    assert a == pytest.approx((0.0, 1.0, -1.0), abs=1e-3)  # +/-4 g: 0.122 mg/LSB
    assert (GYRO_DPS_PER_LSB, ACCEL_G_PER_LSB) == (0.0175, 0.000122)


def test_the_setup_writes_select_119_hz_500_dps_4_g_and_block_updates():
    assert dict(lsm9ds1.SETUP) == {0x10: 0x68, 0x20: 0x70, 0x22: 0x44}


# ------------------------------ the tilt filter ------------------------------


@pytest.mark.parametrize(("roll", "pitch"), [(0, 0), (20, 0), (0, 15), (-12, 8), (35, -5)])
def test_a_resting_board_reports_its_roll_and_pitch(roll, pitch):
    filt = TiltFilter()
    settle(filt, accel=up_for(roll, pitch))
    assert tilt_angles(filt.up) == pytest.approx((roll, pitch), abs=0.05)


def test_no_orientation_is_reported_before_gravity_has_been_seen():
    filt = TiltFilter()
    filt.update(STILL, (0.0, 0.0, 0.0), DT)  # a dead accelerometer reads zero
    assert filt.up is None


def test_the_gyro_offset_is_learned_at_rest_and_the_yaw_then_holds():
    filt = TiltFilter()
    offset = (3.0, -2.0, 1.5)  # dps; the chip's zero-rate level is tens of dps at worst
    settle(filt, gyro=offset, seconds=2.5)
    assert filt.bias_known and filt.bias == pytest.approx(offset, abs=0.01)
    start = filt.yaw_deg
    settle(filt, gyro=offset, seconds=20.0)
    assert abs(filt.yaw_deg - start) < 0.1  # 1.5 dps uncorrected would be 30 degrees
    assert tilt_angles(filt.up) == pytest.approx((0.0, 0.0), abs=0.05)


def test_there_is_no_yaw_until_the_gyro_offset_is_known():
    filt = TiltFilter()
    for i in range(round(3.0 * ODR_HZ)):  # never still: the rate swings by several dps
        filt.update((5.0 * math.sin(i), 4.0 * math.cos(i * 1.7), 0.0), up_for(10, 0), DT)
    assert filt.bias_known is False and filt.yaw_deg is None
    assert tilt_angles(filt.up)[0] == pytest.approx(10.0, abs=1.0)  # tilt is still followed


def test_a_turn_about_the_vertical_is_integrated_into_the_yaw():
    filt = TiltFilter()
    settle(filt)
    assert filt.bias_known
    settle(filt, gyro=(0.0, 0.0, 30.0), seconds=3.0)
    assert filt.yaw_deg == pytest.approx(90.0, abs=1.0)
    assert tilt_angles(filt.up) == pytest.approx((0.0, 0.0), abs=0.05)


def test_a_steady_turn_is_not_mistaken_for_a_gyro_offset():
    filt = TiltFilter()
    settle(filt)
    settle(filt, gyro=(0.0, 0.0, 20.0), seconds=6.0)  # a smooth pivot, six bias windows long
    assert filt.bias == pytest.approx((0.0, 0.0, 0.0), abs=0.01)
    stopped = filt.yaw_deg
    settle(filt, seconds=5.0)
    assert abs(filt.yaw_deg - stopped) < 0.1


def test_a_fast_roll_is_followed_by_the_gyro_without_waiting_for_the_accelerometer():
    filt = TiltFilter()
    settle(filt)
    rate, seconds = 100.0, 0.3  # a tip-over: 30 degrees in 0.3 s
    for i in range(1, round(seconds * ODR_HZ) + 1):
        filt.update((rate, 0.0, 0.0), up_for(rate * i * DT, 0.0), DT)
    assert tilt_angles(filt.up)[0] == pytest.approx(rate * seconds, abs=3.0)


def test_a_fast_roll_is_followed_before_the_gyro_offset_is_known_too():
    filt = TiltFilter()
    for i in range(round(0.5 * ODR_HZ)):  # half a second, never still: no offset yet
        filt.update((2.0 * math.sin(i), 0.0, 0.0), LEVEL, DT)
    assert filt.bias_known is False
    rate, seconds = 100.0, 0.3
    for i in range(1, round(seconds * ODR_HZ) + 1):
        filt.update((rate, 0.0, 0.0), up_for(rate * i * DT, 0.0), DT)
    assert tilt_angles(filt.up)[0] == pytest.approx(rate * seconds, abs=6.0)


def test_a_push_that_is_not_gravity_does_not_tilt_the_estimate():
    filt = TiltFilter()
    settle(filt)
    for _ in range(round(1.0 * ODR_HZ)):  # 0.6 g sideways for a second: a hard knock
        filt.update(STILL, (0.0, 0.6, 1.0), DT)
    assert abs(tilt_angles(filt.up)[0]) < 1.0  # trusting it would read 31 degrees
    assert filt.accel_rejected > 0


def test_a_second_of_braking_moves_the_estimate_by_a_small_bounded_amount():
    filt = TiltFilter()
    settle(filt)
    for _ in range(round(1.0 * ODR_HZ)):  # 0.1 g along the mower: it still reads close to 1 g
        filt.update(STILL, (0.1, 0.0, 1.0), DT)
    assert abs(tilt_angles(filt.up)[1]) < 2.5  # the accelerometer alone would say 5.7 degrees


def test_a_long_gap_between_samples_starts_the_filter_again():
    filt = TiltFilter()
    settle(filt, accel=up_for(25, 0))
    filt.update(STILL, LEVEL, 5.0)  # the reader stalled; the board may have moved meanwhile
    assert filt.bias_known is False and filt.yaw_deg is None and filt.restarts == 1
    settle(filt, seconds=0.5)
    assert tilt_angles(filt.up)[0] == pytest.approx(0.0, abs=0.5)


# ------------------------------ the driver, off SIM ------------------------------


@pytest.fixture
def real(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(bno085_driver, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(bno085_driver, "RETRY_S", 0.02)


class FakeBus:
    """The LSM9DS1 registers the driver touches. ``accel`` and ``gyro`` are what it reads."""

    def __init__(self, who=0x68, accel=LEVEL, gyro=STILL, fail_reads=False):
        self.who, self.accel, self.gyro = who, accel, gyro
        self.fail_reads = fail_reads
        self.writes: list[tuple[int, int, int]] = []
        self.closed = False

    def read_byte_data(self, addr, reg):
        if reg == lsm9ds1.WHO_AM_I:
            return self.who
        if self.fail_reads:
            raise OSError(121, "Remote I/O error")
        time.sleep(0.001)
        return 0x03  # STATUS_REG: gyro and accelerometer data ready

    def write_byte_data(self, addr, reg, value):
        self.writes.append((addr, reg, value))

    def read_i2c_block_data(self, addr, reg, length):
        if reg == lsm9ds1.OUT_X_L_G:
            values, scale = self.gyro, GYRO_DPS_PER_LSB
        else:
            values, scale = self.accel, ACCEL_G_PER_LSB
        return list(struct.pack("<hhh", *(round(v / scale) for v in values)))

    def close(self):
        self.closed = True


def install_smbus(monkeypatch, bus, present=True):
    opened: list[int] = []

    def SMBus(number):  # noqa: N802 - mirrors smbus2
        opened.append(number)
        return bus

    mod = types.ModuleType("smbus2")
    mod.SMBus = SMBus
    monkeypatch.setitem(sys.modules, "smbus2", mod)
    real_exists = bno085_driver.os.path.exists
    monkeypatch.setattr(
        bno085_driver.os.path,
        "exists",
        lambda p: present if str(p).startswith("/dev/i2c-") else real_exists(p),
    )
    return opened


async def wait_for(predicate, timeout=4.0):
    import asyncio

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = await predicate() if asyncio.iscoroutinefunction(predicate) else predicate()
        if value:
            return value
        await asyncio.sleep(0.01)
    return None


SENSE_HAT = {"transport": "lsm9ds1-i2c", "i2c_bus": 1}


def test_the_sense_hat_transport_defaults_to_the_chips_own_address():
    cfg = ImuConfig.from_dict(SENSE_HAT)
    assert (cfg.transport, cfg.i2c_bus, cfg.i2c_address) == ("lsm9ds1-i2c", 1, 0x6A)
    assert ImuConfig.from_dict({"transport": "i2c"}).i2c_address == 0x4A  # the BNO085 keeps its own


@pytest.mark.asyncio
async def test_a_resting_sense_hat_becomes_a_real_reading(real, monkeypatch):
    bus = FakeBus(accel=up_for(6.0, -2.0))
    opened = install_smbus(monkeypatch, bus)
    driver = BNO085Driver(SENSE_HAT)
    await driver.initialize()
    await driver.start()
    try:
        o = await wait_for(driver.read_orientation)
        assert opened == [1]
        assert [(reg, value) for _, reg, value in bus.writes] == list(lsm9ds1.SETUP)
        assert (o["roll"], o["pitch"]) == pytest.approx((6.0, -2.0), abs=0.3)
        assert o["source"] == "real" and o["age_s"] < 0.5
        assert o["yaw"] is None  # never a compass heading
        assert o["heading_reference"] == "power_on"
        assert math.hypot(*o["accel"]) == pytest.approx(9.80665, rel=0.01)  # m/s^2
        assert driver.status()["source"] == "real"
    finally:
        await driver.stop()
    assert bus.closed


@pytest.mark.asyncio
async def test_the_yaw_appears_once_the_gyro_offset_has_been_learned(real, monkeypatch):
    bus = FakeBus(gyro=(1.0, 0.5, -0.7))
    install_smbus(monkeypatch, bus)
    driver = BNO085Driver(SENSE_HAT)
    await driver.initialize()
    await driver.start()
    try:
        first = await wait_for(driver.read_orientation)
        assert first["yaw_relative"] is None
        assert first["calibration_status"] == "gyro_offset_unknown"

        async def calibrated():
            o = await driver.read_orientation()
            return o if o and o["calibration_status"] == "gyro_offset_estimated" else None

        o = await wait_for(calibrated)
        assert o is not None and abs(o["yaw_relative"]) < 1.0
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_the_mounting_turns_sensor_axes_into_mower_axes(real, monkeypatch):
    # Board on its side: sensor +x points up, sensor +z points back.
    bus = FakeBus(accel=(1.0, 0.0, 0.0))
    install_smbus(monkeypatch, bus)
    driver = BNO085Driver({**SENSE_HAT, "mounting": {"x": "-z", "y": "+y", "z": "+x"}})
    await driver.initialize()
    await driver.start()
    try:
        o = await wait_for(driver.read_orientation)
        assert (o["roll"], o["pitch"]) == pytest.approx((0.0, 0.0), abs=0.3)
        assert o["accel"] == pytest.approx((0.0, 0.0, 9.80665), abs=0.05)
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_another_chip_at_the_address_is_unavailable_and_never_configured(real, monkeypatch):
    bus = FakeBus(who=0x3D)
    install_smbus(monkeypatch, bus)
    driver = BNO085Driver(SENSE_HAT)
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: "WHO_AM_I" in driver.status()["detail"])
        assert driver.status()["detail"] == (
            "no LSM9DS1 at 0x6a on /dev/i2c-1 (WHO_AM_I reads 0x3d, expected 0x68)"
        )
        assert await driver.read_orientation() is None
        assert bus.writes == [] and bus.closed
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_a_missing_bus_is_unavailable_and_nothing_is_opened(real, monkeypatch):
    opened = install_smbus(monkeypatch, FakeBus(), present=False)
    driver = BNO085Driver(SENSE_HAT)
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: driver.status()["detail"] == "/dev/i2c-1 not present")
        assert await driver.read_orientation() is None and opened == []
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_a_bus_error_while_reading_is_reported_and_the_bus_reopened(real, monkeypatch):
    bus = FakeBus(fail_reads=True)
    opened = install_smbus(monkeypatch, bus)
    driver = BNO085Driver(SENSE_HAT)
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: "read error" in driver.status()["detail"])
        assert await driver.read_orientation() is None
        assert await wait_for(lambda: len(opened) >= 2)  # closed, then opened again
        assert driver.status()["source"] == "unavailable"
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_a_frozen_sense_hat_goes_stale_instead_of_staying_level(real, monkeypatch):
    bus = FakeBus()
    install_smbus(monkeypatch, bus)
    driver = BNO085Driver({**SENSE_HAT, "stale_after_s": 0.2})
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(driver.read_orientation)
        bus.read_byte_data = lambda addr, reg: time.sleep(0.01) or 0x00  # no data ready, ever
        assert await wait_for(lambda: driver.status()["source"] == "unavailable")
        assert await driver.read_orientation() is None
    finally:
        await driver.stop()


def test_the_hardware_config_accepts_the_sense_hat_as_the_imu(tmp_path):
    from backend.src.core.config_loader import ConfigLoader

    (tmp_path / "hardware.yaml").write_text("imu:\n  type: LSM9DS1\n  transport: lsm9ds1-i2c\n")
    (tmp_path / "limits.yaml").write_text("{}\n")
    hardware, _ = ConfigLoader(config_dir=str(tmp_path)).load()
    assert hardware.imu_type == "lsm9ds1-i2c"


# ------------------------------ a yaw that starts again is a new reference ------------------------

LAT0, LON0 = 40.0, -75.0
M_PER_DEG = math.pi / 180.0 * 6_371_000.0


class StepClock:
    """The reader's clock, moved by the test."""

    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_a_stalled_reader_leaves_no_heading_built_on_the_old_yaw(monkeypatch):
    """A stall restarts the yaw at zero. Under its old reference the restart reached the heading
    estimator about 1.5 s after the last sample: inside its 2 s silence limit and, a jump of at
    most 180 deg over that time, inside its turn-rate limit. It was taken for a turn, and the
    fused heading moved by the yaw at the stall while the mower stood still."""
    bus = FakeBus()
    install_smbus(monkeypatch, bus)
    clock = StepClock()
    source = bno085_driver._Lsm9ds1Source(ImuConfig.from_dict(SENSE_HAT), clock=clock)
    est = HeadingEstimator(HeadingConfig(yaw_sign=-1))  # the filter's yaw grows counter-clockwise
    north = 0.0
    references: list[str] = []

    def run(seconds: float, motion: Motion, speed: float = 0.0, clockwise_dps: float = 0.0):
        nonlocal north
        bus.gyro = (0.0, 0.0, -clockwise_dps)  # z is up: a clockwise turn is negative about it
        for _ in range(round(seconds / 0.2)):  # a GPS fix at 5 Hz, IMU samples in between
            est.note_motion(clock.t, motion)
            for _ in range(round(0.2 * ODR_HZ)):
                clock.t += DT
                for s in source.poll():
                    references.append(s.heading_reference)
                    if s.yaw is not None:
                        est.add_imu(clock.t, None, s.yaw, s.heading_reference)
            north += speed * 0.2
            est.add_fix(clock.t, LAT0 + north / M_PER_DEG, LON0, 0.02, "RTK_FIXED")

    run(3.0, Motion.STOPPED)  # gravity seen, gyro offset learned
    run(6.0, Motion.FORWARD, speed=0.5)  # courses north pair the yaw with the compass
    out = est.estimate(clock.t)
    assert out.source == "imu_fused" and abs(angle_diff(out.heading_deg, 0.0)) < 3.0
    run(2.0, Motion.PIVOT, clockwise_dps=45.0)  # 90 deg clockwise, in place
    out = est.estimate(clock.t)
    assert out.source == "imu_fused" and abs(angle_diff(out.heading_deg, 90.0)) < 3.0
    run(0.4, Motion.STOPPED)
    clock.t += 0.5  # the reader stalls: nobody sees what the board does meanwhile
    run(1.4, Motion.STOPPED)  # the gyro offset is learned again and the yaw restarts at zero

    out = est.estimate(clock.t)
    assert not out.valid  # the old offset on the new zero read 0 deg; the mower faces 90
    assert "reference changed" in out.reason
    assert references[0] == "power_on" and references[-1] != "power_on"


@pytest.mark.asyncio
async def test_a_reopened_bus_gives_the_yaw_a_new_reference(real, monkeypatch):
    """A bus error makes the driver open the chip again, with a new filter: a new zero."""
    bus = FakeBus()
    install_smbus(monkeypatch, bus)
    driver = BNO085Driver(SENSE_HAT)
    await driver.initialize()
    await driver.start()

    async def renewed():
        o = await driver.read_orientation()
        return o if o and o["heading_reference"] != "power_on" else None

    try:
        first = await wait_for(driver.read_orientation)
        assert first["heading_reference"] == "power_on"
        bus.fail_reads = True
        assert await wait_for(lambda: driver.reopens >= 2)
        bus.fail_reads = False
        o = await wait_for(renewed)
        assert o is not None and o["heading_reference"].startswith("filter_restart_")
    finally:
        await driver.stop()
