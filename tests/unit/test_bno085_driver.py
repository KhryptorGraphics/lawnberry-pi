"""BNO085 driver: the UART-RVC parser, mounting, staleness, and honest unavailability.

No hardware: frames are hand-built, plus the one real frame the datasheet prints
(Hillcrest BNO080 Datasheet 1000-3927 v1.3, section 1.3.5.2).
"""

from __future__ import annotations

import struct
import sys
import time
import types

import pytest

from backend.src.drivers.sensors import bno085_driver
from backend.src.drivers.sensors.bno085_driver import (
    BNO085Driver,
    ImuConfig,
    ImuSample,
    load_imu_config,
)
from backend.src.drivers.sensors.bno085_rvc import (
    IDENTITY,
    RvcParser,
    euler_to_matrix,
    matrix_to_euler,
    mower_orientation,
    parse_mounting,
    quaternion_to_matrix,
    rotate,
)

DATASHEET_FRAME = bytes.fromhex("AAAA DE 0100 92FF 2508 8DFE ECFF D103 000000 E7")


def frame(index=0, yaw=0.0, pitch=0.0, roll=0.0, accel_mg=(0, 0, 1000)) -> bytes:
    body = struct.pack(
        "<Bhhhhhh", index, round(yaw * 100), round(pitch * 100), round(roll * 100), *accel_mg
    )
    body += b"\x00\x00\x00"
    return b"\xaa\xaa" + body + bytes([sum(body) % 256])


# ------------------------------ RVC parser ------------------------------


def test_the_datasheet_example_frame_decodes_to_the_values_the_datasheet_gives():
    (f,) = RvcParser().feed(DATASHEET_FRAME)
    assert f.index == 222
    assert (f.yaw, f.pitch, f.roll) == pytest.approx((0.01, -1.10, 20.85))
    assert f.accel == pytest.approx((-3.638, -0.196, 9.581), abs=1e-3)  # -371, -20, 977 mg


def test_a_hand_built_frame_round_trips():
    (f,) = RvcParser().feed(frame(7, yaw=-179.99, pitch=45.5, roll=-12.34, accel_mg=(10, -20, 990)))
    assert (f.index, f.yaw, f.pitch, f.roll) == pytest.approx((7, -179.99, 45.5, -12.34))


def test_a_bad_checksum_is_rejected_and_counted():
    bad = bytearray(frame(1, roll=10))
    bad[-1] ^= 0xFF
    parser = RvcParser()
    assert parser.feed(bytes(bad)) == []
    assert parser.rejected == 1
    (f,) = parser.feed(frame(2, roll=11))  # and the stream carries on
    assert f.index == 2 and f.roll == pytest.approx(11)


def test_a_flipped_data_bit_is_rejected_not_reported_as_tilt():
    bad = bytearray(frame(1, roll=1.0))
    bad[8] ^= 0x10  # roll MSB: would read as ~42 degrees
    parser = RvcParser()
    assert parser.feed(bytes(bad)) == [] and parser.rejected == 1


def test_resync_when_the_stream_starts_mid_frame():
    stream = frame(1, roll=1)[7:] + frame(2, roll=2) + frame(3, roll=3)
    parser = RvcParser()
    assert [f.index for f in parser.feed(stream)] == [2, 3]
    assert parser.skipped_bytes == 12


def test_frames_split_across_reads_are_reassembled():
    stream = frame(1, roll=1) + frame(2, roll=2) + frame(3, roll=3)
    parser = RvcParser()
    got = []
    for i in range(0, len(stream), 5):  # 5-byte reads cut every frame, and a header
        got += parser.feed(stream[i : i + 5])
    assert [f.index for f in got] == [1, 2, 3] and parser.rejected == 0


def test_byte_at_a_time_delivery_works():
    parser = RvcParser()
    got = []
    for b in frame(9, pitch=-3.21) + frame(10, pitch=-3.22):
        got += parser.feed(bytes([b]))
    assert [(f.index, f.pitch) for f in got] == [
        (9, pytest.approx(-3.21)),
        (10, pytest.approx(-3.22)),
    ]


def test_garbage_yields_nothing_and_the_buffer_stays_bounded():
    parser = RvcParser()
    assert parser.feed(bytes(range(256)) * 40) == []
    assert parser.feed(b"\xaa" * 5000) == []  # all "headers", no valid frame
    assert len(parser._buf) <= 19 * 16
    (f,) = parser.feed(b"\x00\x01" + frame(4, roll=4))
    assert f.index == 4


def test_a_frame_whose_index_is_0xaa_after_a_stray_0xaa_still_parses():
    (f,) = RvcParser().feed(b"\xaa" + frame(0xAA, roll=5))
    assert f.index == 0xAA and f.roll == pytest.approx(5)


# ------------------------------ mounting ------------------------------


def test_identity_mounting_leaves_the_angles_alone():
    assert parse_mounting(None) == IDENTITY
    assert parse_mounting({"x": "+x", "y": "+y", "z": "+z"}) == IDENTITY
    roll, pitch, yaw = mower_orientation(euler_to_matrix(30, -4, 12), IDENTITY)
    assert (roll, pitch, yaw) == pytest.approx((12, -4, 30))


def test_euler_and_matrix_are_inverse_and_agree_with_the_quaternion():
    assert matrix_to_euler(euler_to_matrix(100, 20, -35)) == pytest.approx((-35, 20, 100))
    # 90 degrees about Z as a quaternion (i, j, k, real)
    q = quaternion_to_matrix(0.0, 0.0, 0.70710678, 0.70710678)
    assert matrix_to_euler(q) == pytest.approx((0, 0, 90), abs=1e-5)


@pytest.mark.parametrize(
    "mounting",
    [
        {"x": "+y", "y": "-x", "z": "+z"},  # flat, turned a quarter
        {"x": "+y", "y": "+x", "z": "-z"},  # upside down
        {"x": "-z", "y": "+y", "z": "+x"},  # on edge: the sensor's X points up
    ],
)
def test_a_remounted_board_gives_the_mowers_own_roll_and_pitch(mounting):
    m = parse_mounting(mounting)
    truth = euler_to_matrix(40, -6, 21)  # the mower: roll 21, pitch -6
    # What the sensor's own rotation is when bolted on that way: R_sensor = R_mower M
    sensor = tuple(
        tuple(sum(truth[r][k] * m[k][c] for k in range(3)) for c in range(3)) for r in range(3)
    )
    roll, pitch, yaw = mower_orientation(sensor, m)
    assert (roll, pitch, yaw) == pytest.approx((21, -6, 40))
    # Gravity along the mower's own Z comes back along Z whatever the mount.
    down_in_sensor = rotate(tuple(zip(*m, strict=True)), (0.0, 0.0, 9.81))
    assert rotate(m, down_in_sensor) == pytest.approx((0.0, 0.0, 9.81))


def test_an_on_edge_board_without_its_mounting_hides_the_tilt():
    """Why the mounting matters for the cutoff: the tilt axis lands on yaw."""
    m = parse_mounting({"x": "-z", "y": "+y", "z": "+x"})
    level, rolled = euler_to_matrix(0, 0, 0), euler_to_matrix(0, 0, 35)

    def as_sensor(truth):
        return tuple(
            tuple(sum(truth[r][k] * m[k][c] for k in range(3)) for c in range(3)) for r in range(3)
        )

    wrong_level = mower_orientation(as_sensor(level), IDENTITY)
    assert max(abs(wrong_level[0]), abs(wrong_level[1])) > 80  # level reads as a rollover
    right = mower_orientation(as_sensor(rolled), m)
    assert right[0] == pytest.approx(35) and right[1] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize(
    "bad",
    [
        {"x": "+x", "y": "+x", "z": "+z"},  # an axis used twice
        {"x": "-x", "y": "+y", "z": "+z"},  # a mirror image, not a rotation
        {"x": "up", "y": "+y", "z": "+z"},
    ],
)
def test_a_mounting_that_is_not_a_rotation_is_refused(bad):
    with pytest.raises(ValueError):
        parse_mounting(bad)
    driver = BNO085Driver({"transport": "uart-rvc", "device": "/dev/null", "mounting": bad})
    assert driver._readable() is False and "invalid IMU configuration" in driver._detail


# ------------------------------ the driver, off SIM ------------------------------


@pytest.fixture
def real(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(bno085_driver, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(bno085_driver, "RETRY_S", 0.02)


class Clock:
    def __init__(self):
        self.t = 50.0

    def __call__(self):
        return self.t


def install_serial(monkeypatch, ports):
    """A fake ``serial`` module whose Serial() hands out ``ports`` in turn."""
    opened = []

    def Serial(device, baud, timeout=None):  # noqa: N802 - mirrors pyserial
        opened.append((device, baud))
        if not ports:
            raise OSError("no more ports")
        return ports.pop(0)

    mod = types.ModuleType("serial")
    mod.Serial = Serial
    monkeypatch.setitem(sys.modules, "serial", mod)
    return opened


class FakeUart:
    def __init__(self, data=b"", repeat=None, fail_after=None):
        self.data = bytearray(data)
        self.repeat = repeat
        self.reads = 0
        self.fail_after = fail_after
        self.closed = False

    def read(self, n):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise OSError(5, "Input/output error")
        if not self.data and self.repeat:
            self.data += self.repeat
        if not self.data:
            time.sleep(0.002)
        out, self.data = bytes(self.data[:n]), self.data[n:]
        return out

    def close(self):
        self.closed = True


async def asyncio_sleep(seconds):
    import asyncio

    await asyncio.sleep(seconds)


async def wait_for(predicate, timeout=3.0):
    import asyncio

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = await predicate() if asyncio.iscoroutinefunction(predicate) else predicate()
        if value:
            return value
        await asyncio.sleep(0.01)
    return None


@pytest.mark.asyncio
async def test_default_config_opens_no_device_and_starts_no_thread(real, monkeypatch):
    opened = install_serial(monkeypatch, [])
    driver = BNO085Driver({})
    await driver.initialize()
    await driver.start()
    assert await driver.read_orientation() is None
    assert opened == [] and driver._thread is None
    st = driver.status()
    assert st["source"] == "unavailable" and "not configured" in st["detail"]


@pytest.mark.asyncio
async def test_a_missing_port_is_unavailable_with_the_device_named(real, monkeypatch, tmp_path):
    opened = install_serial(monkeypatch, [])
    missing = str(tmp_path / "ttyAMA4")
    driver = BNO085Driver({"transport": "uart-rvc", "device": missing})
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: "not present" in driver.status()["detail"])
        assert await driver.read_orientation() is None
        assert driver.status()["detail"] == f"{missing} not present"
        assert opened == []  # a node that is not there is never opened
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_rvc_frames_become_a_real_reading_with_a_relative_yaw(real, monkeypatch, tmp_path):
    device = tmp_path / "ttyFAKE"
    device.touch()
    uart = FakeUart(repeat=frame(1, yaw=77.0, pitch=-2.5, roll=4.0, accel_mg=(0, 0, 1000)))
    opened = install_serial(monkeypatch, [uart])
    driver = BNO085Driver({"transport": "uart-rvc", "device": str(device)})
    await driver.initialize()
    await driver.start()
    try:
        o = await wait_for(driver.read_orientation)
        assert opened == [(str(device), 115200)]
        assert (o["roll"], o["pitch"]) == pytest.approx((4.0, -2.5))
        assert o["source"] == "real" and o["age_s"] < 0.5
        # The yaw is relative to power-up: never offered as a heading.
        assert o["yaw"] is None and o["yaw_relative"] == pytest.approx(77.0)
        assert o["heading_reference"] == "power_on"
        assert o["accel"] == pytest.approx((0.0, 0.0, 9.80665))
        assert o["calibration_status"] is None  # RVC carries no accuracy: not invented
        assert driver.status()["source"] == "real"
    finally:
        await driver.stop()
    assert uart.closed


@pytest.mark.asyncio
async def test_a_sample_older_than_the_threshold_is_not_a_reading(real):
    clock = Clock()
    driver = BNO085Driver({"transport": "uart-rvc", "device": "/dev/null"}, clock=clock)
    driver.initialized = True
    driver._ensure_reader = lambda: None  # no thread: the sample is placed by hand
    driver._sample, driver._sample_at = ImuSample(3.0, 1.0, 10.0, None, "power_on"), clock.t

    clock.t += 0.4
    o = await driver.read_orientation()
    assert o["roll"] == 3.0 and o["age_s"] == pytest.approx(0.4)

    clock.t += 0.2  # 0.6 s old: past the 0.5 s default
    assert await driver.read_orientation() is None
    st = driver.status()
    assert st["source"] == "unavailable" and st["age_s"] == pytest.approx(0.6)
    assert "0.60 s old" in st["detail"]


@pytest.mark.asyncio
async def test_the_stale_threshold_is_configurable(real):
    clock = Clock()
    driver = BNO085Driver(
        {"transport": "uart-rvc", "device": "/dev/null", "stale_after_s": 0.1}, clock=clock
    )
    driver.initialized = True
    driver._ensure_reader = lambda: None
    driver._sample, driver._sample_at = ImuSample(3.0, 1.0, 10.0, None, "power_on"), clock.t
    clock.t += 0.2
    assert await driver.read_orientation() is None


@pytest.mark.asyncio
async def test_the_port_is_reopened_after_a_read_error(real, monkeypatch, tmp_path):
    device = tmp_path / "ttyFAKE"
    device.touch()
    first = FakeUart(repeat=frame(1, roll=1.0), fail_after=3)
    second = FakeUart(repeat=frame(2, roll=2.0))
    opened = install_serial(monkeypatch, [first, second])
    driver = BNO085Driver({"transport": "uart-rvc", "device": str(device)})
    await driver.initialize()
    await driver.start()
    try:

        async def from_second():
            o = await driver.read_orientation()
            return o if o and o["roll"] == pytest.approx(2.0) else None

        assert await wait_for(from_second)
        assert first.closed and len(opened) == 2 and driver.reopens == 2
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_a_silent_port_reports_why(real, monkeypatch, tmp_path):
    device = tmp_path / "ttyFAKE"
    device.touch()
    monkeypatch.setattr(bno085_driver, "SILENCE_REOPEN_S", 0.05)
    install_serial(monkeypatch, [FakeUart(), FakeUart()])
    driver = BNO085Driver({"transport": "uart-rvc", "device": str(device)})
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: "strapping" in driver.status()["detail"])
        assert await driver.read_orientation() is None
    finally:
        await driver.stop()


@pytest.mark.parametrize("transport", ["uart-shtp", "i2c"])
@pytest.mark.asyncio
async def test_sh2_transports_without_the_library_are_unavailable(real, monkeypatch, transport):
    monkeypatch.setitem(sys.modules, "adafruit_bno08x", None)  # import raises ImportError
    opened = install_serial(monkeypatch, [])
    driver = BNO085Driver({"transport": transport, "device": "/dev/null"})
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: driver.status()["detail"] == "adafruit_bno08x not installed")
        assert await driver.read_orientation() is None
        assert driver.status()["source"] == "unavailable"
        assert opened == []  # no silent fall-back to another transport or port
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_sh2_over_uart_reads_the_rotation_vector_through_the_library(
    real, monkeypatch, tmp_path
):
    """Against a fake with the library's real surface (adafruit_bno08x 1.3.3):
    BNO08X_UART(uart), enable_feature(BNO_REPORT_ROTATION_VECTOR), .quaternion = (i, j, k, real)."""
    device = tmp_path / "ttyFAKE"
    device.touch()
    enabled = []

    class FakeBno:
        def __init__(self, uart):
            self.uart = uart
            self.acceleration = (0.0, 0.0, 9.81)
            self.quaternion = (0.0, 0.0, 0.70710678, 0.70710678)  # 90 degrees about Z

        def enable_feature(self, feature):
            enabled.append(feature)

    pkg = types.ModuleType("adafruit_bno08x")
    pkg.BNO_REPORT_ROTATION_VECTOR = 0x05
    pkg.BNO_REPORT_ACCELEROMETER = 0x01
    uart_mod = types.ModuleType("adafruit_bno08x.uart")
    uart_mod.BNO08X_UART = FakeBno
    monkeypatch.setitem(sys.modules, "adafruit_bno08x", pkg)
    monkeypatch.setitem(sys.modules, "adafruit_bno08x.uart", uart_mod)
    opened = install_serial(monkeypatch, [FakeUart()])
    driver = BNO085Driver({"transport": "uart-shtp", "device": str(device)})
    await driver.initialize()
    await driver.start()
    try:
        o = await wait_for(driver.read_orientation)
        assert opened == [(str(device), 3000000)] and enabled == [0x05, 0x01]
        assert (o["roll"], o["pitch"]) == pytest.approx((0.0, 0.0), abs=1e-5)
        assert o["yaw"] is None and o["yaw_relative"] == pytest.approx(90.0, abs=1e-4)
        assert o["heading_reference"] == "magnetic_unverified" and o["source"] == "real"
    finally:
        await driver.stop()


@pytest.mark.asyncio
async def test_a_failed_sh2_start_closes_the_port_it_opened(real, monkeypatch, tmp_path):
    """First contact with a board strapped for another mode: the library's constructor raises."""
    device = tmp_path / "ttyFAKE"
    device.touch()

    def refuse(uart):
        raise RuntimeError("Unprocessable Batch bytes")

    pkg = types.ModuleType("adafruit_bno08x")
    uart_mod = types.ModuleType("adafruit_bno08x.uart")
    uart_mod.BNO08X_UART = refuse
    monkeypatch.setitem(sys.modules, "adafruit_bno08x", pkg)
    monkeypatch.setitem(sys.modules, "adafruit_bno08x.uart", uart_mod)
    ports = [FakeUart() for _ in range(50)]
    used = list(ports)
    install_serial(monkeypatch, ports)
    driver = BNO085Driver({"transport": "uart-shtp", "device": str(device)})
    await driver.initialize()
    await driver.start()
    try:
        assert await wait_for(lambda: "read error" in driver.status()["detail"])
        assert await driver.read_orientation() is None
    finally:
        await driver.stop()
    opened = used[: len(used) - len(ports)]
    assert opened and all(p.closed for p in opened)


@pytest.mark.asyncio
async def test_startup_waits_for_the_first_sample_and_warns_once_only_for_a_real_cause(
    real, monkeypatch, tmp_path
):
    import logging

    from backend.src.services import sensor_manager as sm

    monkeypatch.setattr(sm, "is_simulation_mode", lambda: False)
    device = tmp_path / "ttyFAKE"
    device.touch()
    install_serial(monkeypatch, [FakeUart(repeat=frame(1, roll=2.0))])
    records: list[logging.LogRecord] = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    logging.getLogger("backend.src").addHandler(handler)
    try:
        healthy = sm.IMUSensorInterface(
            sm.SensorCoordinator(), {"transport": "uart-rvc", "device": str(device)}
        )
        assert await healthy.initialize() is True  # waited for the sample: no false alarm
        await healthy._driver.stop()
        bare = sm.IMUSensorInterface(sm.SensorCoordinator())  # a health check's manager
        assert await bare.initialize() is False
        assert records == []
        absent = sm.IMUSensorInterface(
            sm.SensorCoordinator(), {"transport": "uart-rvc", "device": str(tmp_path / "nope")}
        )
        assert await absent.initialize() is False
        await asyncio_sleep(0.1)  # several retries of the same cause: still one line
        await absent._driver.stop()
    finally:
        logging.getLogger("backend.src").removeHandler(handler)
    assert [r.getMessage().split("/")[-1] for r in records] == ["nope not present"]


def test_an_unknown_transport_is_refused_not_guessed(real):
    driver = BNO085Driver({"transport": "spi", "device": "/dev/null"})
    assert driver._readable() is False
    assert "invalid IMU configuration" in driver.status()["detail"]


# ------------------------------ SIM ------------------------------


@pytest.mark.asyncio
async def test_sim_is_unchanged_and_opens_nothing(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    monkeypatch.delenv("SIM_IMU_TILT_SPIKE", raising=False)
    opened = install_serial(monkeypatch, [])
    driver = BNO085Driver({"transport": "uart-rvc", "device": "/dev/null"})
    await driver.initialize()
    await driver.start()
    readings = [await driver.read_orientation() for _ in range(60)]
    assert opened == [] and driver._thread is None
    assert all(abs(r["roll"]) <= 5 and abs(r["pitch"]) <= 3 for r in readings)  # no spike
    assert readings[0]["yaw"] == 0 and readings[1]["yaw"] == 3  # the SIM heading, as before
    assert readings[0]["calibration_status"] == "calibrating"
    assert readings[0]["source"] == "simulated" and driver.status()["source"] == "simulated"


@pytest.mark.asyncio
async def test_the_sim_tilt_spike_stays_opt_in(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    monkeypatch.setenv("SIM_IMU_TILT_SPIKE", "1")
    driver = BNO085Driver({})
    await driver.initialize()
    readings = [await driver.read_orientation() for _ in range(12)]
    assert readings[10]["roll"] >= 35.0 and readings[9]["roll"] < 5.1


# ------------------------------ wiring ------------------------------


@pytest.mark.asyncio
async def test_the_sensor_manager_never_recycles_an_old_imu_reading(real, monkeypatch):
    from backend.src.services import sensor_manager as sm

    monkeypatch.setattr(sm, "is_simulation_mode", lambda: False)
    clock = Clock()
    imu = sm.IMUSensorInterface(sm.SensorCoordinator(), {"transport": "uart-rvc", "device": "/x"})
    imu._driver._clock = clock
    imu._driver.initialized = True
    imu._driver._ensure_reader = lambda: None
    imu._driver._sample, imu._driver._sample_at = (
        ImuSample(12.0, -3.0, 50.0, (0.0, 0.0, 9.8), "power_on"),
        clock.t,
    )
    reading = await imu.read_imu()
    assert (reading.roll, reading.pitch, reading.source) == (12.0, -3.0, "real")
    assert reading.yaw is None and reading.yaw_relative == 50.0  # nothing to steer by
    assert reading.heading_reference == "power_on" and imu.status == sm.SensorStatus.ONLINE

    clock.t += 5.0  # the sensor went quiet
    assert await imu.read_imu() is None
    assert imu.last_reading is None and imu.status == sm.SensorStatus.OFFLINE


@pytest.mark.asyncio
async def test_tractor_state_reports_real_tilt_from_the_driver(real, monkeypatch):
    """Driver -> sensor manager -> tilt monitor -> the tilt block of the tractor state."""
    from backend.src.models.tractor_control import TiltSource
    from backend.src.safety import tractor_safety_monitor as tsm
    from backend.src.services import sensor_manager as sm
    from backend.src.services.websocket_hub import websocket_hub

    monkeypatch.setattr(sm, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(tsm, "is_simulation_mode", lambda: False)
    manager = sm.SensorManager(imu_config={"transport": "uart-rvc", "device": "/x"})
    drv = manager.imu._driver
    drv.initialized = True
    drv._ensure_reader = lambda: None
    drv._sample, drv._sample_at = ImuSample(6.0, -2.0, 0.0, None, "power_on"), drv._clock()
    monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)

    assert await tsm._default_imu_reader() == (6.0, -2.0)

    class Tractor:
        tilt_limit_deg = None
        tilt_provider = None

    class Triggers:
        def trigger_tilt(self, roll, pitch, limit):
            return max(abs(roll), abs(pitch)) >= limit

        def clear_tilt(self):
            pass

    monitor = tsm.TractorSafetyMonitor(
        Tractor(), watchdog=None, tilt_threshold_degrees=30.0, trigger_manager=Triggers()
    )
    await monitor._check_tilt()
    tilt = monitor.tilt_status()
    assert tilt.source == TiltSource.REAL and tilt.tilt_protection_active is True
    assert (tilt.roll_deg, tilt.pitch_deg) == (6.0, -2.0)

    drv._sample = None  # the IMU stops: the reader hands the monitor nothing, not the old value
    assert await tsm._default_imu_reader() is None


def test_the_shipped_config_names_the_sense_hat_over_the_link():
    """WP2: the HAT is on the Alta, so the shipped Pi config reads its stream, not a local
    chip at 0x6A, and carries no address of a chip that is no longer on this board."""
    cfg = load_imu_config("config")
    assert cfg["type"] == "LSM9DS1"
    imu = ImuConfig.from_dict(cfg)
    assert imu.transport == "remote-udp"
    assert (imu.listen_address, imu.port, imu.peer_address) == (
        "10.73.56.1",
        47801,
        "10.73.56.2",
    )
    assert imu.key_env == "LAWNBERRY_CONTROLLER_LINK_KEY"  # a name, never the key
    assert imu.device is None  # no serial port is opened, the GPS port least of all
    assert parse_mounting(cfg.get("mounting")) == IDENTITY
