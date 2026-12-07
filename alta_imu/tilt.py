"""Tilt and a relative yaw from LSM9DS1 samples: the backend's filter, copied.

This is a copy of ``backend/src/drivers/sensors/lsm9ds1.py`` (``tilt_angles``,
``TiltFilter``, and the helpers they use), which imports only ``math``. It is
copied rather than imported because ``alta_imu`` is a standalone package like
``controller_agent``: the board runs it on its own, and the Pi's backend never
imports it.

``tests/unit/test_alta_imu_tilt_parity.py`` feeds both copies the same random
samples and asserts equal output, so the two cannot drift apart unnoticed. Any
change here must be made there too (or the other way round).

Pure maths and constants: no I/O.
"""

from __future__ import annotations

import math

Vec = tuple[float, float, float]

G_MS2 = 9.80665
ODR_HZ = 119.0


def tilt_angles(up: Vec) -> tuple[float, float]:
    """(roll, pitch) in degrees from the direction of "up" in body axes.

    The same convention as ``bno085_rvc.matrix_to_euler``: "up" is the third row of the
    body-to-reference rotation, (-sin p, cos p sin r, cos p cos r).
    """
    roll = math.degrees(math.atan2(up[1], up[2]))
    pitch = -math.degrees(math.asin(max(-1.0, min(1.0, up[0]))))
    return roll, pitch


def _norm(v: Vec) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _unit(v: Vec) -> Vec:
    n = _norm(v)
    return (v[0] / n, v[1] / n, v[2] / n)


class TiltFilter:
    """Gravity direction and relative yaw from LSM9DS1 samples. One ``update`` per sample."""

    def __init__(
        self,
        *,
        # How fast gravity corrects the gyroscope once its offset is known. Long, so that a
        # second of braking or of a side slope change is not read as tilt: 0.1 g held for
        # 1 s moves the estimate 2 degrees; 0.5 dps of leftover offset costs 1 degree.
        tau_s: float = 2.0,
        tau_unknown_offset_s: float = 0.1,  # and before: 30 dps of offset then costs 3 degrees
        accel_lowpass_s: float = 0.05,
        accel_tolerance_g: float = 0.1,  # farther from 1 g than this is not gravity alone
        window: int = 119,  # samples in one "is it still?" window: one second
        quiet_gyro_dps: float = 0.6,  # largest per-axis standard deviation of a still window
        quiet_accel_g: float = 0.02,
        max_offset_dps: float = 40.0,  # the datasheet's zero-rate level is +/-30 dps
        rest_rate_dps: float = 1.0,  # a known offset only follows a board turning slower
        max_gap_s: float = 0.1,  # a longer gap between samples starts the filter again
    ) -> None:
        self.tau_s = tau_s
        self.tau_unknown_offset_s = tau_unknown_offset_s
        self.accel_lowpass_s = accel_lowpass_s
        self.accel_tolerance_g = accel_tolerance_g
        self.window = window
        self.quiet_gyro_dps = quiet_gyro_dps
        self.quiet_accel_g = quiet_accel_g
        self.max_offset_dps = max_offset_dps
        self.rest_rate_dps = rest_rate_dps
        self.max_gap_s = max_gap_s
        self.accel_rejected = 0
        self.reset()

    def reset(self) -> None:
        self._up: Vec | None = None
        self._accel: Vec | None = None  # low-passed specific force, g
        self._bias: Vec | None = None
        self._yaw = 0.0
        self._win: list[tuple[Vec, float]] = []

    # ------------------------------ what it knows ------------------------------

    @property
    def up(self) -> Vec | None:
        """Unit vector toward "up" in sensor axes; None until gravity has been seen."""
        return self._up

    @property
    def accel_g(self) -> Vec | None:
        return self._accel

    @property
    def bias_known(self) -> bool:
        return self._bias is not None

    @property
    def bias(self) -> Vec | None:
        return self._bias

    @property
    def yaw_deg(self) -> float | None:
        """Degrees turned about the vertical since the offset was learned; None before."""
        return self._yaw if self._bias is not None else None

    # ------------------------------ one sample ------------------------------

    def update(self, gyro_dps: Vec, accel_g: Vec, dt: float) -> None:
        if dt > self.max_gap_s:
            self.reset()  # the board may have moved while nobody looked
            dt = 0.0
        dt = max(dt, 0.0)
        if self._accel is None:
            self._accel = accel_g
        else:
            k = dt / (self.accel_lowpass_s + dt) if dt > 0 else 0.0
            self._accel = tuple(  # type: ignore[assignment]
                low + k * (new - low) for low, new in zip(self._accel, accel_g, strict=True)
            )
        accel = self._accel
        norm = _norm(accel)
        gravity_like = abs(norm - 1.0) <= self.accel_tolerance_g
        self._learn_offset(gyro_dps, _norm(accel_g))

        if self._up is None:
            if gravity_like:
                self._up = _unit(accel)
            return

        bias = self._bias or (0.0, 0.0, 0.0)
        w = tuple(math.radians(g - b) for g, b in zip(gyro_dps, bias, strict=True))
        up = self._up
        # A direction fixed in the world, seen from a body turning at w: d(up)/dt = up x w.
        up = _unit(
            (
                up[0] + (up[1] * w[2] - up[2] * w[1]) * dt,
                up[1] + (up[2] * w[0] - up[0] * w[2]) * dt,
                up[2] + (up[0] * w[1] - up[1] * w[0]) * dt,
            )
        )
        if self._bias is not None:
            turn = math.degrees(w[0] * up[0] + w[1] * up[1] + w[2] * up[2]) * dt
            self._yaw = (self._yaw + turn + 180.0) % 360.0 - 180.0
        if gravity_like:
            tau = self.tau_s if self._bias is not None else self.tau_unknown_offset_s
            k = dt / (tau + dt) if dt > 0 else 0.0
            target = _unit(accel)
            up = _unit(  # type: ignore[arg-type]
                tuple(u + k * (t - u) for u, t in zip(up, target, strict=True))
            )
        else:
            self.accel_rejected += 1
        self._up = up

    def _learn_offset(self, gyro_dps: Vec, accel_norm: float) -> None:
        self._win.append((gyro_dps, accel_norm))
        if len(self._win) < self.window:
            return
        win, self._win = self._win, []
        n = len(win)
        mean = tuple(sum(g[i] for g, _ in win) / n for i in range(3))
        spread = max(math.sqrt(sum((g[i] - mean[i]) ** 2 for g, _ in win) / n) for i in range(3))
        norm_mean = sum(a for _, a in win) / n
        norm_spread = math.sqrt(sum((a - norm_mean) ** 2 for _, a in win) / n)
        if spread > self.quiet_gyro_dps or norm_spread > self.quiet_accel_g:
            return  # shaking or turning unevenly: not a still window
        if abs(norm_mean - 1.0) > self.accel_tolerance_g:
            return
        if max(abs(m) for m in mean) > self.max_offset_dps:
            return  # more than the chip can be off by: it is turning
        if self._bias is not None and (
            max(abs(m - b) for m, b in zip(mean, self._bias, strict=True)) > self.rest_rate_dps
        ):
            return  # a steady turn, not a drifted offset
        self._bias = mean  # type: ignore[assignment]
