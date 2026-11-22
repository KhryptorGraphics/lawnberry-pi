"""BNO08x UART-RVC frame parser and the mounting-orientation math.

Frame layout (Hillcrest "BNO080 Datasheet" 1000-3927 v1.3, section 1.3.5.2,
figure 1-25; the same layout is parsed by ``adafruit_bno08x_rvc`` 1.0.24):

    byte 0-1   header 0xAA 0xAA
    byte 2     index, counts 0-255
    byte 3-4   yaw    int16 LE, 0.01 deg, +/-180, rotation about Z since reset
    byte 5-6   pitch  int16 LE, 0.01 deg, +/-90,  rotation about Y
    byte 7-8   roll   int16 LE, 0.01 deg, +/-180, rotation about X
    byte 9-14  accel x, y, z, int16 LE, mg
    byte 15-17 reserved (zero)
    byte 18    checksum = sum of bytes 2..17, modulo 256

115200 8N1, 100 frames a second. Rotations apply in the order yaw, pitch, roll.

Pure functions and a byte-stream parser: no I/O here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from struct import unpack_from

FRAME_LEN = 19
HEADER = b"\xaa\xaa"
MG_TO_MS2 = 0.00980665

Matrix = tuple[tuple[float, float, float], ...]
IDENTITY: Matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class RvcFrame:
    index: int
    yaw: float  # degrees, relative to where the sensor pointed at power-up
    pitch: float  # degrees
    roll: float  # degrees
    accel: tuple[float, float, float]  # m/s^2, sensor axes


class RvcParser:
    """Feeds on whatever bytes a read returned; yields every whole, checksum-valid frame.

    A bad checksum or a false header costs one byte: the search resumes at the
    next 0xAA 0xAA, so the stream resynchronises by itself.
    """

    def __init__(self, max_buffer: int = FRAME_LEN * 16) -> None:
        self._buf = bytearray()
        self._max = max_buffer
        self.rejected = 0  # candidate frames dropped for a bad checksum
        self.skipped_bytes = 0  # bytes that belonged to no frame

    def feed(self, data: bytes) -> list[RvcFrame]:
        self._buf += data
        frames: list[RvcFrame] = []
        while True:
            start = self._buf.find(HEADER)
            if start < 0:
                # Nothing that can start a frame, except a lone trailing 0xAA.
                keep = 1 if self._buf.endswith(b"\xaa") else 0
                self._discard(len(self._buf) - keep)
                break
            self._discard(start)
            if len(self._buf) < FRAME_LEN:
                break
            if sum(self._buf[2:18]) % 256 == self._buf[18]:
                frames.append(self._decode(self._buf))
                del self._buf[:FRAME_LEN]
            else:
                self.rejected += 1
                self._discard(1)
        if len(self._buf) > self._max:  # cannot happen with the loop above; a hard bound anyway
            self._discard(len(self._buf) - FRAME_LEN)
        return frames

    def _discard(self, count: int) -> None:
        if count > 0:
            self.skipped_bytes += count
            del self._buf[:count]

    @staticmethod
    def _decode(buf: bytearray) -> RvcFrame:
        index, yaw, pitch, roll, ax, ay, az = unpack_from("<Bhhhhhh", buf, 2)
        return RvcFrame(
            index=index,
            yaw=yaw * 0.01,
            pitch=pitch * 0.01,
            roll=roll * 0.01,
            accel=(ax * MG_TO_MS2, ay * MG_TO_MS2, az * MG_TO_MS2),
        )


# ------------------------------ rotations ------------------------------


def euler_to_matrix(yaw: float, pitch: float, roll: float) -> Matrix:
    """Degrees -> rotation matrix Rz(yaw) Ry(pitch) Rx(roll), sensor frame to reference frame."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def quaternion_to_matrix(i: float, j: float, k: float, real: float) -> Matrix:
    """Unit quaternion in the order the SH-2 rotation vector reports it (i, j, k, real)."""
    n = math.sqrt(i * i + j * j + k * k + real * real)
    if n == 0:
        raise ValueError("zero quaternion")
    i, j, k, real = i / n, j / n, k / n, real / n
    return (
        (1 - 2 * (j * j + k * k), 2 * (i * j - k * real), 2 * (i * k + j * real)),
        (2 * (i * j + k * real), 1 - 2 * (i * i + k * k), 2 * (j * k - i * real)),
        (2 * (i * k - j * real), 2 * (j * k + i * real), 1 - 2 * (i * i + j * j)),
    )


def matrix_to_euler(m: Matrix) -> tuple[float, float, float]:
    """Rotation matrix -> (roll, pitch, yaw) in degrees, inverse of ``euler_to_matrix``."""
    pitch = -math.asin(max(-1.0, min(1.0, m[2][0])))
    roll = math.atan2(m[2][1], m[2][2])
    yaw = math.atan2(m[1][0], m[0][0])
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def parse_mounting(mounting: dict | None) -> Matrix:
    """``{x: "+x", y: "+y", z: "+z"}`` -> matrix M with v_mower = M v_sensor.

    Each mower axis (x forward, y left, z up) names the sensor axis that points
    along it, with a sign. Must be a rotation: every sensor axis used once and
    the handedness kept. Anything else raises ValueError rather than guess.
    """
    if not mounting:
        return IDENTITY
    rows = []
    for axis in ("x", "y", "z"):
        spec = str(mounting.get(axis, f"+{axis}")).strip().lower()
        sign = -1.0 if spec.startswith("-") else 1.0
        name = spec.lstrip("+-")
        if name not in _AXES:
            raise ValueError(f"imu.mounting.{axis}: {spec!r} is not one of +x -x +y -y +z -z")
        rows.append(tuple(sign * c for c in _AXES[name]))
    m: Matrix = tuple(rows)
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    if abs(det - 1.0) > 1e-9:
        raise ValueError(
            "imu.mounting is not a rotation (an axis is used twice, or it is a mirror image)"
        )
    return m


def rotate(m: Matrix, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(m[r][c] * v[c] for c in range(3)) for r in range(3))  # type: ignore[return-value]


def mower_orientation(sensor: Matrix, mounting: Matrix) -> tuple[float, float, float]:
    """(roll, pitch, yaw) of the mower from the sensor's rotation and how it is mounted.

    The remap is applied to the rotation (R_mower = R_sensor M^T), not by
    swapping Euler angles, so a board mounted on its side or upside down is
    handled the same way as a flat one.
    """
    body = tuple(
        tuple(sum(sensor[r][k] * mounting[c][k] for k in range(3)) for c in range(3))
        for r in range(3)
    )
    return matrix_to_euler(body)


__all__ = [
    "FRAME_LEN",
    "IDENTITY",
    "RvcFrame",
    "RvcParser",
    "euler_to_matrix",
    "matrix_to_euler",
    "mower_orientation",
    "parse_mounting",
    "quaternion_to_matrix",
    "rotate",
]
