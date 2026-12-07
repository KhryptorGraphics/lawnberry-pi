"""Background sampler for the Raspberry Pi Sense HAT on the Alta's header I2C.

* LSM9DS1 accelerometer + gyroscope (0x6a) run at the configured ODR into the
  chip's 32-slot FIFO; a thread drains it several times per FIFO length, so
  no sample is lost while the thread keeps up (overruns are counted).
* LSM9DS1 magnetometer (0x1c) at 40 Hz, LPS25H pressure (0x5c) and HTS221
  humidity (0x5f) at 1 Hz.
* Samples land in a ring buffer (65 s) that the panel reads at a few Hz.

Only those four sensors' control registers are ever written. The LED matrix
controller (0x46) is never addressed and no GPIO is touched (header pin 22 is
its reset line).
"""

from __future__ import annotations

import collections
import ctypes
import fcntl
import glob
import json
import math
import os
import threading
import time
from array import array

from . import imu_math as m
from . import tilt
from .errors import ConflictError, ImuError, ImuUnavailable, ValidationError
from .files import write_private

BUS_GLOB = "/sys/bus/platform/devices/ff805000.i2c/i2c-*"  # Alta header I2C_AO (pins 3/5)
SETTINGS_PATH = "/etc/altapanel/imu.json"
AG, MAG, BARO, HUMID = 0x6A, 0x1C, 0x5C, 0x5F
WHO_AM_I = {AG: 0x68, MAG: 0x3D, BARO: 0xBD, HUMID: 0xBC}
MAG_ODR_HZ = 40
BUFFER_SECONDS = 65
ENV_EVERY_S = 2.0
RATE_WINDOW_S = 5.0
MAX_CSV_SECONDS = 60
MAG_COLLECT_MAX_S = 120
MAG_COLLECT_MAX_POINTS = 5000

DEFAULTS = {
    "accel_range": 2,
    "gyro_range": 245,
    "odr": 119,
    "shock_g": 1.0,
    "tilt_deg": 25.0,
    "filter_tau_s": 1.0,
}
COLUMNS = ("t", "ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz", "roll", "pitch")


# ---- I2C transport


class _Msg(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("len", ctypes.c_uint16),
        ("buf", ctypes.POINTER(ctypes.c_uint8)),
    ]


class _RdwrData(ctypes.Structure):
    _fields_ = [("msgs", ctypes.POINTER(_Msg)), ("nmsgs", ctypes.c_uint32)]


I2C_RDWR = 0x0707
I2C_M_RD = 0x0001


class I2cBus:
    """Register access through I2C_RDWR: the register-pointer write and the
    read are one combined transfer, so other users of the bus cannot slip in
    between them."""

    def __init__(self, path: str):
        self.path = path
        self._fd = os.open(path, os.O_RDWR)

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _transfer(self, msgs: list[_Msg]) -> None:
        array_type = _Msg * len(msgs)
        packed = array_type(*msgs)
        data = _RdwrData(ctypes.cast(packed, ctypes.POINTER(_Msg)), len(msgs))
        fcntl.ioctl(self._fd, I2C_RDWR, data)

    def read(self, address: int, register: int, length: int) -> bytes:
        out = (ctypes.c_uint8 * 1)(register)
        into = (ctypes.c_uint8 * length)()
        self._transfer([_Msg(address, 0, 1, out), _Msg(address, I2C_M_RD, length, into)])
        return bytes(into)

    def write(self, address: int, register: int, value: int) -> None:
        out = (ctypes.c_uint8 * 2)(register, value)
        self._transfer([_Msg(address, 0, 2, out)])


def find_bus() -> I2cBus:
    paths = sorted(glob.glob(BUS_GLOB))
    if not paths:
        raise FileNotFoundError(
            "the header I2C bus (ff805000.i2c) is not enabled; see alta-i2c-ao.service"
        )
    return I2cBus("/dev/" + os.path.basename(paths[0]))


# ---- ring buffer


class Ring:
    """Fixed-size column store; `seq` counts every row ever appended."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.columns = [array("d", bytes(8 * capacity)) for _ in COLUMNS]
        self.seq = 0

    def append(self, row) -> None:
        index = self.seq % self.capacity
        for column, value in zip(self.columns, row, strict=False):
            column[index] = value
        self.seq += 1

    @property
    def first(self) -> int:
        return max(0, self.seq - self.capacity)

    def value(self, column: int, seq: int) -> float:
        return self.columns[column][seq % self.capacity]

    def seq_after(self, t: float) -> int:
        """The first sequence number whose time is >= t."""
        low, high = self.first, self.seq
        while low < high:
            mid = (low + high) // 2
            if self.value(0, mid) < t:
                low = mid + 1
            else:
                high = mid
        return low

    def rows(self, start: int, end: int, stride: int = 1, columns=None) -> list[list[float]]:
        columns = range(len(COLUMNS)) if columns is None else columns
        start = max(start, self.first)
        if stride > 1:
            start += (-start) % stride  # aligned, so successive reads join up
        return [
            [self.columns[c][s % self.capacity] for c in columns] for s in range(start, end, stride)
        ]

    def column(self, column: int, start: int, end: int) -> list[float]:
        start = max(start, self.first)
        values = self.columns[column]
        return [values[s % self.capacity] for s in range(start, end)]


# ---- settings


def validate_config(values, current: dict) -> dict:
    if not isinstance(values, dict):
        raise ValidationError("Invalid settings.")
    config = dict(current)

    def number(name, low, high, label, unit):
        value = values[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            raise ValidationError(f"{label} must be between {low} and {high} {unit}.")
        return float(value)

    for name, table, label in (
        ("accel_range", m.ACCEL_RANGES, "Accelerometer range"),
        ("gyro_range", m.GYRO_RANGES, "Gyroscope range"),
        ("odr", m.ODRS, "Sample rate"),
    ):
        if name in values:
            if values[name] not in table or isinstance(values[name], bool):
                raise ValidationError(f"{label} must be one of {', '.join(str(k) for k in table)}.")
            config[name] = next(k for k in table if k == values[name])
    if "shock_g" in values:
        config["shock_g"] = number("shock_g", 0.1, 16, "The shock threshold", "g")
    if "tilt_deg" in values:
        config["tilt_deg"] = number("tilt_deg", 3, 89, "The tilt threshold", "°")
    if "filter_tau_s" in values:
        config["filter_tau_s"] = number("filter_tau_s", 0.05, 20, "The filter time constant", "s")
    return config


def load_settings(path: str) -> dict:
    settings = {
        "config": dict(DEFAULTS),
        "calibration": {
            "gyro_bias": [0.0, 0.0, 0.0],
            "gyro_at": None,
            "level": m.IDENTITY,
            "level_at": None,
            "mag": None,
        },
    }
    try:
        with open(path, encoding="utf-8") as handle:
            stored = json.load(handle)
    except (OSError, ValueError):
        return settings
    if isinstance(stored, dict):
        try:
            settings["config"] = validate_config(stored.get("config") or {}, settings["config"])
        except ValidationError:
            pass
        calibration = stored.get("calibration")
        if isinstance(calibration, dict):
            settings["calibration"].update(
                {k: v for k, v in calibration.items() if k in settings["calibration"]}
            )
    return settings


# ---- the sampler


class SenseHat:
    def __init__(
        self,
        *,
        open_bus=find_bus,
        settings_path: str = SETTINGS_PATH,
        wall=time.time,
        monotonic=time.monotonic,
    ):
        self._open_bus = open_bus
        self.settings_path = settings_path
        self._wall = wall
        self._monotonic = monotonic
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        settings = load_settings(settings_path)
        self.config = settings["config"]
        self.calibration = settings["calibration"]
        self.bus = None
        self.state = "starting"
        self.error = ""
        self.present = {}
        self.read_errors = 0
        self._mag_cache = None  # latest magnetometer reading, calibrated and levelled (uT)
        self._reset_stream()
        self.events: collections.deque = collections.deque(maxlen=200)
        self.env = {}
        self._env_at = -math.inf
        self._mag_at = -math.inf
        self._mag_body = None  # latest magnetometer reading, body frame, uncalibrated (uT)
        self._mag_collect: dict | None = None
        self._humid_cal = None
        self._analysis = (0.0, None)

    def _reset_stream(self) -> None:
        self.ring = Ring(int(self.config["odr"] * BUFFER_SECONDS) + 1)
        self.filter = m.ComplementaryFilter(self.config["filter_tau_s"])
        # The Pi's own tilt filter (a copy of backend/src/drivers/sensors/lsm9ds1.py): the same
        # gravity direction and relative yaw the backend fuses, so both boards agree.
        self.tilt = tilt.TiltFilter()
        self.detector = m.EventDetector(self.config["shock_g"], self.config["tilt_deg"])
        self.overruns = 0
        self.dropped = 0
        self._drained_at = None
        self._last_t = 0.0
        self._rate_history: collections.deque = collections.deque()
        self._started = self._monotonic()

    # ---- lifecycle

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="sensehat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def _run(self) -> None:
        while not self._stop.is_set():
            began = self._monotonic()
            try:
                self.step()
            except OSError as exc:
                with self._lock:
                    self.state = "error"
                    self.error = f"I2C error: {exc.strerror or exc}"
                    self.read_errors += 1
                    self._close()
                self._stop.wait(5)
                continue
            delay = 5.0 if self.state != "running" else self._tick() - (self._monotonic() - began)
            self._stop.wait(max(0.005, delay))

    def _tick(self) -> float:
        return min(0.1, 12 / self.config["odr"])  # drain at well under half a FIFO (32 slots)

    def _close(self) -> None:
        if self.bus is not None:
            try:
                self.bus.close()
            except OSError:
                pass
        self.bus = None

    # ---- hardware

    def _open(self) -> None:
        try:
            self.bus = self._open_bus()
        except OSError as exc:
            self.state, self.error = "unavailable", str(exc.strerror or exc)
            return
        present = {}
        for address, expected in WHO_AM_I.items():
            try:
                present[address] = self.bus.read(address, 0x0F, 1)[0] == expected
            except OSError:
                present[address] = False
        self.present = present
        if not present[AG]:
            self.state, self.error = (
                "unavailable",
                "No LSM9DS1 at 0x6a on the header I2C bus: is the Sense HAT fitted?",
            )
            self._close()
            return
        self._configure_ag()
        if present[MAG]:
            for register, value in (
                (0x20, 0xD8),  # temperature compensation, XY high performance, 40 Hz
                (0x21, 0x00),  # +-4 gauss
                (0x23, 0x08),  # Z high performance
                (0x22, 0x00),
            ):  # continuous conversion
                self.bus.write(MAG, register, value)
        if present[BARO]:
            self.bus.write(BARO, 0x20, 0x94)  # power on, 1 Hz, block data update
        if present[HUMID]:
            self.bus.write(HUMID, 0x20, 0x85)  # power on, block data update, 1 Hz
            self._humid_cal = self.bus.read(HUMID, 0x30 | 0x80, 16)
        self.state, self.error = "running", ""

    def _configure_ag(self) -> None:
        odr = m.ODRS[self.config["odr"]]
        fs_xl = m.ACCEL_RANGES[self.config["accel_range"]][0]
        fs_g = m.GYRO_RANGES[self.config["gyro_range"]][0]
        bus = self.bus
        bus.write(AG, 0x2E, 0x00)  # FIFO bypass: empties it
        bus.write(AG, 0x10, odr << 5 | fs_g << 3)  # CTRL_REG1_G: gyro ODR (accel follows) and range
        bus.write(AG, 0x20, odr << 5 | fs_xl << 3)  # CTRL_REG6_XL
        bus.write(AG, 0x22, 0x04)  # CTRL_REG8: register address auto-increment
        bus.write(AG, 0x23, 0x02)  # CTRL_REG9: FIFO enabled
        bus.write(AG, 0x2E, 0xC0)  # FIFO_CTRL: continuous mode
        self._drained_at = None

    def step(self) -> None:
        """One sampler iteration: drain the FIFO, read the magnetometer when
        due, the environment sensors every few seconds."""
        with self._lock:
            if self.bus is None:
                self._open()
                if self.bus is None:
                    return
            now = self._monotonic()
            self._drain(now)
            if self.present.get(MAG) and now - self._mag_at >= 1 / MAG_ODR_HZ:
                self._read_mag(now)
            if now - self._env_at >= ENV_EVERY_S:
                self._env_at = now
                self._read_env()
            self._changed.notify_all()

    def _drain(self, now: float) -> None:
        source = self.bus.read(AG, 0x2F, 1)[0]
        count = source & 0x3F
        odr = self.config["odr"]
        if source & 0x40 and self._drained_at is not None:
            self.overruns += 1
            self.dropped += max(0, round((now - self._drained_at) * odr) - count)
        self._drained_at = now
        if count:
            data = self.bus.read(AG, 0x18, 12 * count)
            wall = self._wall()
            for i in range(count):
                self._ingest(data[12 * i : 12 * i + 12], wall - (count - 1 - i) / odr, 1 / odr)
        history = self._rate_history
        history.append((now, self.ring.seq))
        while len(history) > 2 and now - history[1][0] >= RATE_WINDOW_S:
            history.popleft()

    def _processed(self, a, g):
        bias = self.calibration["gyro_bias"]
        level = self.calibration["level"]
        g = (g[0] - bias[0], g[1] - bias[1], g[2] - bias[2])
        return m.mat_vec(level, a), m.mat_vec(level, g)

    def _mag_processed(self):
        if self._mag_body is None:
            return None
        mag = self._mag_body
        cal = self.calibration["mag"]
        if cal:
            mag = m.apply_mag_calibration(mag, cal["offset"], cal["scale"])
        return m.mat_vec(self.calibration["level"], mag)

    def _ingest(self, slot: bytes, t: float, dt: float) -> None:
        a, g = m.convert_slot(slot, self.config["accel_range"], self.config["gyro_range"])
        a, g = self._processed(a, g)
        roll, pitch = self.filter.update(a, g, dt)
        self.tilt.update(g, a, dt)  # (gyro, accel): the backend's argument order
        t = max(t, self._last_t + 1e-6)
        self._last_t = t
        for event in self.detector.feed(t, a, roll, pitch):
            self.events.appendleft(event)
        mag = self._mag_cache if self._mag_cache is not None else (math.nan, math.nan, math.nan)
        self.ring.append((t, *a, *g, *mag, roll, pitch))

    def _read_mag(self, now: float) -> None:
        data = self.bus.read(MAG, 0x27, 7)
        if not data[0] & 0x08:
            return
        self._mag_at = now
        self._mag_body = m.mag_to_body(m.le16(data[1:7]))
        self._mag_cache = self._mag_processed()
        collect = self._mag_collect
        if (
            collect is not None
            and len(collect["points"]) < MAG_COLLECT_MAX_POINTS
            and now - collect["started"] < MAG_COLLECT_MAX_S
        ):
            collect["points"].append(self._mag_body)

    def _read_env(self) -> None:
        env = {"imu_temp_c": round(m.le16(self.bus.read(AG, 0x15, 2))[0] / 16 + 25, 1)}
        if self.present.get(BARO):
            raw = self.bus.read(BARO, 0x28 | 0x80, 5)
            pressure = raw[0] | raw[1] << 8 | raw[2] << 16
            env["pressure_hpa"] = round(pressure / 4096, 2)
            env["baro_temp_c"] = round(42.5 + m.s16(raw[3], raw[4]) / 480, 1)
        if self.present.get(HUMID) and self._humid_cal:
            env.update(humidity_from(self._humid_cal, self.bus.read(HUMID, 0x28 | 0x80, 4)))
        env["at"] = self._wall()
        self.env = env

    # ---- configuration

    def _save(self) -> None:
        payload = (
            json.dumps({"config": self.config, "calibration": self.calibration}, indent=2) + "\n"
        )
        try:
            write_private(self.settings_path, payload.encode())
        except OSError as exc:
            raise ImuError(f"Cannot save {self.settings_path}: {exc.strerror or exc}") from None

    def configure(self, values) -> dict:
        with self._lock:
            config = validate_config(values, self.config)
            rate_changed = config["odr"] != self.config["odr"]
            hardware = any(
                config[k] != self.config[k] for k in ("odr", "accel_range", "gyro_range")
            )
            self.config = config
            self.detector.shock_g, self.detector.tilt_deg = config["shock_g"], config["tilt_deg"]
            self.filter.time_constant = config["filter_tau_s"]
            if hardware and self.bus is not None:
                if rate_changed:
                    self._reset_stream()
                self._configure_ag()
            self._save()
        return {"ok": True, "config": dict(self.config)}

    # ---- calibration

    def _collect(self, seconds: float) -> tuple[list, list]:
        """Accel and gyro rows (processed) of the next `seconds`."""
        with self._lock:
            if self.state != "running":
                raise ImuUnavailable("The IMU is not running.")
            start = self.ring.seq
            deadline = self._monotonic() + seconds + 3
            needed = max(10, int(seconds * self.config["odr"]))
            while self.ring.seq - start < needed:
                remaining = deadline - self._monotonic()
                if remaining <= 0 or self.state != "running":
                    raise ImuUnavailable("The IMU stopped delivering samples.")
                self._changed.wait(min(remaining, 0.5))
            rows = self.ring.rows(start, self.ring.seq, columns=range(1, 7))
        return [r[0:3] for r in rows], [r[3:6] for r in rows]

    def calibrate(self, action, seconds: float = 2.0) -> dict:
        if action == "gyro":
            accel, gyro = self._collect(seconds)
            check_still(accel, gyro)
            with self._lock:
                self.calibration["gyro_bias"] = gyro_bias_after(
                    mean(gyro), self.calibration["level"], self.calibration["gyro_bias"]
                )
                self.calibration["gyro_at"] = self._wall()
                self._save()
            return {"ok": True, "message": "Gyroscope bias stored."}
        if action == "level":
            accel, gyro = self._collect(seconds)
            check_still(accel, gyro)
            with self._lock:
                self.calibration["level"] = level_after(mean(accel), self.calibration["level"])
                self.calibration["level_at"] = self._wall()
                self._mag_cache = self._mag_processed()
                self.filter.roll = None
                self._save()
            return {
                "ok": True,
                "message": "Level stored: the current attitude now reads roll 0°, pitch 0°.",
            }
        with self._lock:
            if action == "mag_start":
                if not self.present.get(MAG):
                    raise ImuUnavailable("No magnetometer found.")
                self._mag_collect = {"started": self._monotonic(), "points": []}
                return {
                    "ok": True,
                    "message": "Collecting: turn the sensor slowly through every direction.",
                }
            if action == "mag_cancel":
                self._mag_collect = None
                return {"ok": True, "message": "Magnetometer calibration cancelled."}
            if action == "mag_finish":
                if self._mag_collect is None:
                    raise ConflictError("No magnetometer calibration is running.")
                points = list(self._mag_collect["points"])
                try:
                    fit = m.fit_magnetometer(points)
                except ValueError as exc:
                    raise ValidationError(f"Calibration failed: {exc}.") from None
                needed = 0.75 if fit["mode"] == "2d" else 0.4
                if fit["coverage"] < needed:
                    raise ValidationError(
                        f"Calibration failed: only {fit['coverage'] * 100:.0f} % of directions "
                        f"were covered (need {needed * 100:.0f} %). Keep turning, then finish "
                        "again."
                    )
                self._mag_collect = None
                self.calibration["mag"] = {**fit, "at": self._wall()}
                self._mag_cache = self._mag_processed()
                self._save()
                return {
                    "ok": True,
                    "message": f"Magnetometer calibrated ({fit['mode'].upper()}, field "
                    f"{fit['field_ut']:.1f} µT, residual {fit['residual_pct']:.1f} %).",
                }
            if action in ("clear_gyro", "clear_level", "clear_mag"):
                what = action[6:]
                if what == "gyro":
                    self.calibration.update(gyro_bias=[0.0, 0.0, 0.0], gyro_at=None)
                elif what == "level":
                    self.calibration.update(level=m.IDENTITY, level_at=None)
                    self.filter.roll = None
                else:
                    self.calibration["mag"] = None
                self._mag_cache = self._mag_processed()
                self._save()
                return {"ok": True, "message": f"The {what} calibration was cleared."}
        raise ValidationError("Unknown calibration action.")

    def clear_events(self) -> dict:
        with self._lock:
            self.events.clear()
        return {"ok": True}

    # ---- views

    def _measured_rate(self) -> float | None:
        history = self._rate_history
        if len(history) < 2 or history[-1][0] - history[0][0] < 1:
            return None
        return (history[-1][1] - history[0][1]) / (history[-1][0] - history[0][0])

    def status(self) -> dict:
        with self._lock:
            ring = self.ring
            latest = ring.rows(ring.seq - 1, ring.seq)[0] if ring.seq else None
            recent = (
                ring.rows(ring.seq_after(latest[0] - 0.5), ring.seq, columns=(1, 2, 3))
                if latest
                else []
            )
            mag_raw = self._mag_body
            collect = self._mag_collect
            collecting = None
            if collect is not None:
                points = collect["points"]
                center = (
                    [(max(p[i] for p in points) + min(p[i] for p in points)) / 2 for i in range(3)]
                    if points
                    else [0, 0, 0]
                )
                collecting = {
                    "points": len(points),
                    "elapsed_s": round(self._monotonic() - collect["started"], 1),
                    "coverage": round(m.coverage(points, center), 2),
                    "planar_coverage": round(m.planar_coverage(points, center), 2),
                    "max_s": MAG_COLLECT_MAX_S,
                }
            data = {
                "state": self.state,
                "error": self.error,
                "sensors": {
                    "lsm9ds1": bool(self.present.get(AG)),
                    "magnetometer": bool(self.present.get(MAG)),
                    "lps25h": bool(self.present.get(BARO)),
                    "hts221": bool(self.present.get(HUMID)),
                },
                "bus": getattr(self.bus, "path", ""),
                "config": dict(self.config),
                "choices": {
                    "accel_range": list(m.ACCEL_RANGES),
                    "gyro_range": list(m.GYRO_RANGES),
                    "odr": list(m.ODRS),
                },
                "rate": {
                    "nominal_hz": self.config["odr"],
                    "measured_hz": _round(self._measured_rate(), 2),
                    "samples": ring.seq,
                    "dropped": self.dropped,
                    "fifo_overruns": self.overruns,
                    "read_errors": self.read_errors,
                    "buffer_s": round(ring.capacity / self.config["odr"]),
                },
                "env": dict(self.env),
                "tilt": None,
                "events": [dict(e) for e in list(self.events)[:50]],
                "calibration": {
                    "gyro_bias_dps": [round(v, 3) for v in self.calibration["gyro_bias"]],
                    "gyro_at": self.calibration["gyro_at"],
                    "level_at": self.calibration["level_at"],
                    "mag": self.calibration["mag"],
                    "mag_collecting": collecting,
                },
            }
        data["tilt"] = self.tilt_state()
        if latest:
            t, ax, ay, az, gx, gy, gz, mx, my, mz, roll, pitch = latest
            accel_roll, accel_pitch = m.accel_angles((ax, ay, az))
            up = mean(recent) if recent else (ax, ay, az)
            mag = None if math.isnan(mx) else (mx, my, mz)
            heading = m.tilt_heading(up, mag) if mag else None
            data["latest"] = {
                "t": t,
                "accel_g": _r3((ax, ay, az), 4),
                "accel_ms2": _r3((ax * m.G, ay * m.G, az * m.G), 3),
                "accel_magnitude_g": round(m.norm((ax, ay, az)), 4),
                "gyro_dps": _r3((gx, gy, gz), 3),
                "mag_ut": _r3(mag, 2) if mag else None,
                "mag_field_ut": round(m.norm(mag), 2) if mag else None,
                "mag_raw_ut": _r3(mag_raw, 2) if mag_raw else None,
                "accel_roll_deg": round(accel_roll, 2),
                "accel_pitch_deg": round(accel_pitch, 2),
                "roll_deg": round(roll, 2),
                "pitch_deg": round(pitch, 2),
                "heading_deg": round(heading, 1) if heading is not None else None,
            }
        data["heading_state"] = heading_state(data)
        return data

    def tilt_state(self) -> dict:
        """What the stream carries: the backend filter's gravity direction, yaw and offset."""
        with self._lock:
            up = self.tilt.up
            return {
                "up": None if up is None else [round(v, 6) for v in up],
                "yaw_deg": None if self.tilt.yaw_deg is None else round(self.tilt.yaw_deg, 3),
                "bias_known": self.tilt.bias_known,
                "restarts": getattr(self.tilt, "restarts", 0),
            }

    def samples(self, since, rate, window) -> dict:
        """Chart data: rows newer than `since` (a sequence number), thinned to
        about `rate` per second, at most `window` seconds back."""
        try:
            since = int(since or 0)
            rate = min(50.0, max(1.0, float(rate or 25)))
            window = min(60.0, max(1.0, float(window or 30)))
        except ValueError:
            raise ValidationError("Invalid chart query.") from None
        with self._lock:
            ring = self.ring
            stride = max(1, round(self.config["odr"] / rate))
            if not ring.seq:
                return {"seq": 0, "stride": stride, "rows": []}
            start = max(since + 1, ring.seq_after(ring.value(0, ring.seq - 1) - window))
            rows = ring.rows(start, ring.seq, stride, columns=range(10))
            seq = ring.seq
        return {
            "seq": seq - 1,
            "stride": stride,
            "rows": [
                [round(r[0], 3)] + [None if math.isnan(v) else round(v, 4) for v in r[1:]]
                for r in rows
            ],
        }

    def analysis(self) -> dict:
        """Vibration metrics over 1 s and 10 s and the spectrum of |a| (cached 1 s)."""
        now = self._monotonic()
        cached_at, cached = self._analysis
        if cached is not None and now - cached_at < 1.0:
            return cached
        with self._lock:
            ring = self.ring
            odr = self.config["odr"]
            if not ring.seq:
                return {}
            end = ring.seq
            start = ring.seq_after(ring.value(0, end - 1) - 10)
            columns = [ring.column(c, start, end) for c in (1, 2, 3)]
        one_second = max(0, len(columns[0]) - int(odr))
        magnitude = [math.sqrt(x * x + y * y + z * z) for x, y, z in zip(*columns, strict=False)]
        spectrum = m.spectrum(magnitude, odr)
        result = {
            "window_1s": _rounded(m.vibration([c[one_second:] for c in columns])),
            "window_10s": _rounded(m.vibration(columns)),
            "spectrum": None
            if spectrum is None
            else {
                "n": spectrum["n"],
                "resolution_hz": round(spectrum["resolution_hz"], 4),
                "nyquist_hz": odr / 2,
                "amplitudes_g": [
                    round(v, 5) for v in m.downsample_max(spectrum["amplitudes_g"], 256)
                ],
                "peak": None
                if spectrum["peak"] is None
                else {
                    "hz": round(spectrum["peak"]["hz"], 2),
                    "amplitude_g": round(spectrum["peak"]["amplitude_g"], 5),
                },
            },
        }
        self._analysis = (now, result)
        return result

    def csv(self, seconds) -> bytes:
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            raise ValidationError("Choose how many seconds to download.") from None
        if not 1 <= seconds <= MAX_CSV_SECONDS:
            raise ValidationError(f"Choose 1 to {MAX_CSV_SECONDS} seconds.")
        with self._lock:
            ring = self.ring
            if not ring.seq:
                raise ImuUnavailable("No samples yet.")
            rows = ring.rows(ring.seq_after(ring.value(0, ring.seq - 1) - seconds), ring.seq)
        lines = [
            "time_unix_s,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,mx_uT,my_uT,mz_uT,roll_deg,pitch_deg"
        ]
        for r in rows:
            lines.append(
                f"{r[0]:.4f}," + ",".join("" if math.isnan(v) else f"{v:.5f}" for v in r[1:])
            )
        return ("\n".join(lines) + "\n").encode()


# ---- helpers (pure; tested)


def mean(rows) -> tuple:
    n = len(rows)
    return tuple(sum(r[i] for r in rows) / n for i in range(3))


def check_still(accel, gyro) -> None:
    """Refuse a calibration taken while the sensor moved."""
    magnitudes = [m.norm(a) for a in accel]
    avg = sum(magnitudes) / len(magnitudes)
    spread = math.sqrt(sum((v - avg) ** 2 for v in magnitudes) / len(magnitudes))
    gyro_spread = max(
        math.sqrt(sum((g[i] - sum(r[i] for r in gyro) / len(gyro)) ** 2 for g in gyro) / len(gyro))
        for i in range(3)
    )
    if spread > 0.03 or gyro_spread > 3.0:
        raise ValidationError(
            f"The sensor moved during the measurement (|a| varied by {spread:.3f} g, rotation by "
            f"{gyro_spread:.1f} °/s). Keep it still and try again."
        )


def gyro_bias_after(mean_processed, level, bias) -> list[float]:
    """Processed gyro = level · (raw - bias); the new bias is the mean raw rate."""
    raw = m.mat_vec(m.transpose(level), mean_processed)
    return [raw[i] + bias[i] for i in range(3)]


def level_after(mean_processed_accel, level) -> list:
    """A level matrix that turns the current gravity direction onto +Z."""
    return m.mat_mul(m.rotation_between(mean_processed_accel, (0.0, 0.0, 1.0)), level)


def humidity_from(cal: bytes, out: bytes) -> dict:
    """HTS221 relative humidity (%) and temperature (deg C) from its 16
    calibration bytes (0x30..0x3F) and output bytes (0x28..0x2B)."""
    h0, h1 = cal[0] / 2, cal[1] / 2
    t0 = (cal[2] | (cal[5] & 0x03) << 8) / 8
    t1 = (cal[3] | (cal[5] & 0x0C) << 6) / 8
    h0_out, h1_out = m.s16(cal[6], cal[7]), m.s16(cal[10], cal[11])
    t0_out, t1_out = m.s16(cal[12], cal[13]), m.s16(cal[14], cal[15])
    h_out, t_out = m.s16(out[0], out[1]), m.s16(out[2], out[3])
    result = {}
    if h1_out != h0_out:
        result["humidity_pct"] = round(
            min(100.0, max(0.0, h0 + (h_out - h0_out) * (h1 - h0) / (h1_out - h0_out))), 1
        )
    if t1_out != t0_out:
        result["humid_temp_c"] = round(t0 + (t_out - t0_out) * (t1 - t0) / (t1_out - t0_out), 1)
    return result


def heading_state(data: dict) -> dict:
    """How far the heading can be trusted, with the reason."""
    cal = data["calibration"]
    latest = data.get("latest") or {}
    if not data["sensors"]["magnetometer"]:
        return {"level": "error", "text": "no magnetometer"}
    if cal["mag_collecting"]:
        return {"level": "warn", "text": "calibrating: keep turning the sensor"}
    if not cal["mag"]:
        return {
            "level": "warn",
            "text": "magnetometer not calibrated: the heading can be tens of degrees off",
        }
    field = latest.get("mag_field_ut")
    if field is not None and not 20 <= field <= 70:
        return {
            "level": "warn",
            "text": f"field {field:.0f} µT is outside Earth's 25–65 µT: magnetic disturbance",
        }
    return {
        "level": "ok",
        "text": f"calibrated ({cal['mag']['mode'].upper()}, residual "
        f"{cal['mag']['residual_pct']:.1f} %)",
    }


def _round(value, digits):
    return None if value is None else round(value, digits)


def _r3(values, digits):
    return [round(v, digits) for v in values]


def _rounded(metrics: dict) -> dict:
    out = {"samples": metrics.get("samples", 0)}
    for key in ("x", "y", "z", "magnitude"):
        if key in metrics:
            out[key] = {
                k: None if v is None else round(v, 5 if k != "crest" else 2)
                for k, v in metrics[key].items()
            }
    return out
