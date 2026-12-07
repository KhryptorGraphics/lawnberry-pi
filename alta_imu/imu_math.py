"""Pure maths for the Sense HAT IMU: unit conversion, orientation, filters,
vibration metrics, FFT and magnetometer calibration. No I/O; plain Python.

Frames: everything is expressed in the LSM9DS1 accelerometer/gyroscope frame
("body frame"). At rest the accelerometer reads +1 g along the axis that
points up. The magnetometer die has its own axes; `mag_to_body` maps them.
"""

from __future__ import annotations

import cmath
import math

G = 9.80665  # m/s^2 per g

# LSM9DS1 register codes and sensitivities (datasheet table 3).
ACCEL_RANGES = {
    2: (0b00, 0.061),
    4: (0b10, 0.122),
    8: (0b11, 0.244),
    16: (0b01, 0.732),
}  # g: (FS_XL, mg/LSB)
GYRO_RANGES = {245: (0b00, 8.75), 500: (0b01, 17.5), 2000: (0b11, 70.0)}  # dps: (FS_G, mdps/LSB)
ODRS = {59.5: 0b010, 119: 0b011, 238: 0b100, 476: 0b101}  # Hz: ODR_G code
MAG_UT_PER_LSB = 0.014  # +-4 gauss: 0.14 mgauss/LSB = 0.014 uT/LSB


def s16(low: int, high: int) -> int:
    value = low | high << 8
    return value - 65536 if value >= 32768 else value


def le16(data: bytes) -> list[int]:
    return [s16(data[i], data[i + 1]) for i in range(0, len(data) - 1, 2)]


def convert_slot(slot: bytes, accel_range: int, gyro_range: int) -> tuple[tuple, tuple]:
    """One 12-byte FIFO slot (gyro X/Y/Z, then accel X/Y/Z) -> (accel g, gyro deg/s)."""
    gx, gy, gz, ax, ay, az = le16(slot)
    mg = ACCEL_RANGES[accel_range][1]
    mdps = GYRO_RANGES[gyro_range][1]
    return (
        (ax * mg / 1000, ay * mg / 1000, az * mg / 1000),
        (gx * mdps / 1000, gy * mdps / 1000, gz * mdps / 1000),
    )


def mag_to_body(raw: tuple[int, int, int]) -> tuple[float, float, float]:
    """Magnetometer counts -> uT in the body frame. The LSM9DS1 magnetometer's
    Y and Z axes point opposite to the accelerometer's (a 180 degree turn
    about X), as used by RTIMULib for the Sense HAT."""
    x, y, z = raw
    return (x * MAG_UT_PER_LSB, -y * MAG_UT_PER_LSB, -z * MAG_UT_PER_LSB)


# ---- vectors


def norm(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def cross(a, b) -> tuple:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def mat_vec(m, v) -> tuple:
    return tuple(m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3))


def mat_mul(a, b) -> list:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def transpose(m) -> list:
    return [[m[j][i] for j in range(3)] for i in range(3)]


IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def rotation_between(a, b) -> list:
    """The rotation matrix turning direction `a` onto direction `b` (Rodrigues)."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        raise ValueError("zero vector")
    a = [x / na for x in a]
    b = [x / nb for x in b]
    v = cross(a, b)
    c = dot(a, b)
    if c < -0.999999:  # opposite: turn 180 degrees about any perpendicular axis
        axis = cross(a, (1.0, 0.0, 0.0)) if abs(a[0]) < 0.9 else cross(a, (0.0, 1.0, 0.0))
        n = norm(axis)
        x, y, z = (axis[0] / n, axis[1] / n, axis[2] / n)
        return [
            [2 * x * x - 1, 2 * x * y, 2 * x * z],
            [2 * x * y, 2 * y * y - 1, 2 * y * z],
            [2 * x * z, 2 * y * z, 2 * z * z - 1],
        ]
    k = 1 / (1 + c)
    vx = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]
    vx2 = mat_mul(vx, vx)
    return [[IDENTITY[i][j] + vx[i][j] + vx2[i][j] * k for j in range(3)] for i in range(3)]


# ---- orientation


def accel_angles(a) -> tuple[float, float]:
    """(roll, pitch) in degrees from the gravity direction. Roll turns about X
    (positive: right side down when X points forward), pitch about Y."""
    roll = math.degrees(math.atan2(a[1], a[2]))
    pitch = math.degrees(math.atan2(-a[0], math.sqrt(a[1] * a[1] + a[2] * a[2])))
    return roll, pitch


class ComplementaryFilter:
    """Fuses gyro rate (smooth, drifts) with accelerometer angles (noisy,
    absolute). `time_constant` seconds: how fast the accelerometer pulls the
    estimate back; alpha = tau / (tau + dt)."""

    def __init__(self, time_constant: float = 1.0):
        self.time_constant = time_constant
        self.roll: float | None = None
        self.pitch: float | None = None

    def update(self, a, g, dt: float) -> tuple[float, float]:
        roll_a, pitch_a = accel_angles(a)
        if self.roll is None or dt <= 0:
            self.roll, self.pitch = roll_a, pitch_a
            return self.roll, self.pitch
        alpha = self.time_constant / (self.time_constant + dt)
        roll_g = self.roll + g[0] * dt
        # Keep the gyro estimate on the same side of the +-180 wrap as the accelerometer.
        roll_g += 360 * round((roll_a - roll_g) / 360)
        self.roll = alpha * roll_g + (1 - alpha) * roll_a
        self.pitch = alpha * (self.pitch + g[1] * dt) + (1 - alpha) * pitch_a
        self.roll = (self.roll + 180) % 360 - 180
        return self.roll, self.pitch


def tilt_heading(a, m) -> float | None:
    """Magnetic heading of the body X axis in degrees (0 = magnetic north,
    90 = east), compensated for tilt: `a` is the accelerometer (points up at
    rest), `m` the calibrated magnetic field, both in the body frame."""
    if norm(a) < 1e-6 or norm(m) < 1e-6:
        return None
    up = [x / norm(a) for x in a]
    east = cross(m, up)
    if norm(east) < 1e-6:  # field parallel to gravity
        return None
    east = [x / norm(east) for x in east]
    north = cross(up, east)
    return math.degrees(math.atan2(east[0], north[0])) % 360


# ---- vibration


def vibration(columns: list[list[float]]) -> dict:
    """Per-axis AC metrics of acceleration samples (mean removed): RMS, peak
    (largest deviation) and crest factor (peak / RMS); same for the
    magnitude |a|. `columns` = [x values, y values, z values] in g."""
    n = len(columns[0]) if columns else 0
    if n < 2:
        return {"samples": n}
    result = {"samples": n}
    magnitude = [math.sqrt(x * x + y * y + z * z) for x, y, z in zip(*columns, strict=False)]
    for name, values in (
        ("x", columns[0]),
        ("y", columns[1]),
        ("z", columns[2]),
        ("magnitude", magnitude),
    ):
        mean = sum(values) / n
        rms = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
        peak = max(abs(v - mean) for v in values)
        result[name] = {"rms_g": rms, "peak_g": peak, "crest": peak / rms if rms > 1e-12 else None}
    return result


def fft(values: list[complex]) -> list[complex]:
    """Iterative radix-2 FFT; len(values) must be a power of two."""
    n = len(values)
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    data = list(values)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            data[i], data[j] = data[j], data[i]
    size = 2
    while size <= n:
        step = cmath.exp(-2j * math.pi / size)
        half = size // 2
        for start in range(0, n, size):
            w = 1
            for k in range(start, start + half):
                t = w * data[k + half]
                data[k + half] = data[k] - t
                data[k] += t
                w *= step
        size *= 2
    return data


def spectrum(values: list[float], rate: float, *, min_peak_hz: float = 1.0) -> dict | None:
    """Single-sided amplitude spectrum (g) of the newest power-of-two block of
    `values` (mean removed, Hann window), and its dominant frequency at or
    above `min_peak_hz` (slow tilting is not vibration)."""
    n = 1
    while n * 2 <= len(values):
        n *= 2
    if n < 16 or rate <= 0:
        return None
    block = values[-n:]
    mean = sum(block) / n
    window = [0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]
    gain = sum(window) / 2  # single-sided amplitude correction
    bins = fft([(v - mean) * w for v, w in zip(block, window, strict=False)])
    amplitudes = [abs(bins[k]) / gain for k in range(n // 2 + 1)]
    resolution = rate / n
    first = max(1, math.ceil(min_peak_hz / resolution))
    peak = None
    if first < len(amplitudes) - 1:
        k = max(range(first, len(amplitudes) - 1), key=amplitudes.__getitem__)
        a, b, c = amplitudes[k - 1], amplitudes[k], amplitudes[k + 1]
        denominator = a - 2 * b + c
        offset = 0.5 * (a - c) / denominator if denominator else 0.0
        peak = {"hz": (k + offset) * resolution, "amplitude_g": b}
    return {
        "n": n,
        "rate_hz": rate,
        "resolution_hz": resolution,
        "amplitudes_g": amplitudes,
        "peak": peak,
    }


def downsample_max(values: list[float], buckets: int) -> list[float]:
    """Shrink a spectrum for display, keeping each bucket's maximum."""
    if len(values) <= buckets:
        return list(values)
    size = len(values) / buckets
    return [
        max(values[int(i * size) : max(int(i * size) + 1, int((i + 1) * size))])
        for i in range(buckets)
    ]


# ---- magnetometer calibration

_DIRECTIONS = [
    (x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)
]


def coverage(points, center) -> float:
    """Share of 26 evenly spread directions (cube faces, edges, corners)
    that at least two of the centred samples point to."""
    counts = [0] * len(_DIRECTIONS)
    for p in points:
        v = (p[0] - center[0], p[1] - center[1], p[2] - center[2])
        n = norm(v)
        if n:
            best = max(
                range(len(_DIRECTIONS)), key=lambda i: dot(v, _DIRECTIONS[i]) / norm(_DIRECTIONS[i])
            )
            counts[best] += 1
    return sum(1 for c in counts if c >= 2) / len(_DIRECTIONS)


def planar_coverage(points, center) -> float:
    """Share of 12 heading sectors (30 degrees each) covered in the X/Y plane."""
    sectors = set()
    for p in points:
        dx, dy = p[0] - center[0], p[1] - center[1]
        if dx or dy:
            sectors.add(int((math.degrees(math.atan2(dy, dx)) % 360) // 30))
    return len(sectors) / 12


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [list(matrix[i]) + [vector[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("singular system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(n):
            if r != col:
                factor = rows[r][col] / rows[col][col]
                for c in range(col, n + 1):
                    rows[r][c] -= factor * rows[col][c]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def _least_squares(features: list[list[float]], targets: list[float]) -> list[float]:
    """Coefficients c minimising sum((f . c - target)^2)."""
    k = len(features[0])
    ata = [[0.0] * k for _ in range(k)]
    atb = [0.0] * k
    for f, t in zip(features, targets, strict=False):
        for i in range(k):
            atb[i] += f[i] * t
            for j in range(k):
                ata[i][j] += f[i] * f[j]
    return _solve(ata, atb)


def fit_magnetometer(points, *, min_points: int = 50) -> dict:
    """Hard-iron offset and soft-iron (per-axis) scale from samples taken
    while the sensor was turned around.

    * Turned in all directions: axis-aligned ellipsoid fit in 3D,
      x^2 + B y^2 + C z^2 + D x + E y + F z + G = 0.
    * Only turned flat (the field's Z hardly changed, e.g. a mower driven or
      turned in a circle): ellipse fit in X/Y; Z keeps offset 0, scale 1.

    Returns {mode, offset[3] uT, scale[3], field_ut, residual_pct, coverage};
    ValueError if the data cannot give a calibration."""
    if len(points) < min_points:
        raise ValueError(f"only {len(points)} samples; turn the sensor for longer")
    spans = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
    if min(spans[0], spans[1]) < 5:
        raise ValueError("the sensor was not turned enough (the field changed by less than 5 uT)")
    planar = spans[2] < 0.25 * min(spans[0], spans[1])
    targets = [-p[0] * p[0] for p in points]
    try:
        if planar:
            b, d, e, g = _least_squares([[y * y, x, y, 1.0] for x, y, _ in points], targets)
            cx, cy = -d / 2, -e / (2 * b)
            k = cx * cx + b * cy * cy - g
            radii = [math.sqrt(k), math.sqrt(k / b)]
            offset = [cx, cy, 0.0]
            mean_r = sum(radii) / 2
            scale = [mean_r / radii[0], mean_r / radii[1], 1.0]
        else:
            b, c, d, e, f, g = _least_squares(
                [[y * y, z * z, x, y, z, 1.0] for x, y, z in points], targets
            )
            cx, cy, cz = -d / 2, -e / (2 * b), -f / (2 * c)
            k = cx * cx + b * cy * cy + c * cz * cz - g
            radii = [math.sqrt(k), math.sqrt(k / b), math.sqrt(k / c)]
            offset = [cx, cy, cz]
            mean_r = sum(radii) / 3
            scale = [mean_r / r for r in radii]
    except (
        ValueError,
        ZeroDivisionError,
    ):  # singular system, or a negative radius^2 (not an ellipsoid)
        raise ValueError(
            "the samples do not describe a sphere; turn the sensor through more directions"
        ) from None
    corrected = [apply_mag_calibration(p, offset, scale) for p in points]
    if planar:
        lengths = [math.hypot(p[0], p[1]) for p in corrected]
    else:
        lengths = [norm(p) for p in corrected]
    mean_len = sum(lengths) / len(lengths)
    residual = math.sqrt(sum((v - mean_len) ** 2 for v in lengths) / len(lengths)) / mean_len * 100
    return {
        "mode": "2d" if planar else "3d",
        "offset": offset,
        "scale": scale,
        "field_ut": mean_len,
        "residual_pct": residual,
        "coverage": planar_coverage(points, offset) if planar else coverage(points, offset),
        "points": len(points),
    }


def apply_mag_calibration(m, offset, scale) -> tuple:
    return (
        (m[0] - offset[0]) * scale[0],
        (m[1] - offset[1]) * scale[1],
        (m[2] - offset[2]) * scale[2],
    )


# ---- events


class EventDetector:
    """Shock: the dynamic acceleration | |a| - 1 g | exceeds `shock_g`; one
    event per burst (bursts closer than `holdoff` s merge, keeping the peak).
    Tilt: roll or pitch beyond `tilt_deg`; ends 2 degrees below it."""

    HYSTERESIS_DEG = 2.0

    def __init__(self, shock_g: float, tilt_deg: float, holdoff: float = 0.5):
        self.shock_g = shock_g
        self.tilt_deg = tilt_deg
        self.holdoff = holdoff
        self._shock: dict | None = None
        self._tilt: dict | None = None

    def feed(self, t: float, a, roll: float, pitch: float) -> list[dict]:
        """Returns new events; a shock event dict keeps being updated (peak)
        while its burst lasts."""
        events = []
        dynamic = abs(norm(a) - 1.0)
        if dynamic > self.shock_g:
            if self._shock is not None and t - self._shock["last"] <= self.holdoff:
                if dynamic > self._shock["event"]["value"]:
                    self._shock["event"]["value"] = round(dynamic, 3)
                    self._shock["event"]["detail"] = _shock_detail(a)
                self._shock["last"] = t
            else:
                event = {
                    "t": t,
                    "kind": "shock",
                    "value": round(dynamic, 3),
                    "unit": "g",
                    "detail": _shock_detail(a),
                }
                self._shock = {"event": event, "last": t}
                events.append(event)
        angle = max(abs(roll), abs(pitch))
        if self._tilt is None and angle > self.tilt_deg:
            event = {
                "t": t,
                "kind": "tilt",
                "value": round(angle, 1),
                "unit": "°",
                "detail": f"roll {roll:.1f}°, pitch {pitch:.1f}°",
            }
            self._tilt = {"event": event, "start": t, "max": angle}
            events.append(event)
        elif self._tilt is not None:
            self._tilt["max"] = max(self._tilt["max"], angle)
            if angle < self.tilt_deg - self.HYSTERESIS_DEG:
                events.append(
                    {
                        "t": t,
                        "kind": "tilt-end",
                        "value": round(self._tilt["max"], 1),
                        "unit": "°",
                        "detail": f"level again after {t - self._tilt['start']:.1f} s; "
                        f"largest tilt {self._tilt['max']:.1f}°",
                    }
                )
                self._tilt = None
        return events


def _shock_detail(a) -> str:
    return f"|a| {norm(a):.2f} g; x {a[0]:.2f}, y {a[1]:.2f}, z {a[2]:.2f} g"
