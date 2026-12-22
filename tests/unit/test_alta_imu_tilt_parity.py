"""The Alta's copy of the backend's tilt filter must behave exactly like the backend's.

`alta_imu/tilt.py` is a copy (the Alta runs it without the backend); this keeps the
two honest. Same pattern as `test_controller_agent_protocol.py`: one set of inputs,
both implementations, equal output.
"""

from __future__ import annotations

import random

import pytest

from alta_imu.tilt import TiltFilter as AltaFilter
from alta_imu.tilt import tilt_angles as alta_angles
from backend.src.drivers.sensors.lsm9ds1 import (
    TiltFilter as BackendFilter,
)
from backend.src.drivers.sensors.lsm9ds1 import (
    tilt_angles as backend_angles,
)

SAMPLES = 2000


def gaussian_samples(seed: int = 7):
    """A plausible run: still, turning, shaking, a stall, then still again."""
    rng = random.Random(seed)
    dt = 1.0 / 119.0
    for index in range(SAMPLES):
        phase = index // 300
        if phase == 0:  # still: the offset is learned
            gyro = [rng.gauss(0.0, 0.05) for _ in range(3)]
            accel = [rng.gauss(0.0, 0.01), rng.gauss(0.0, 0.01), 1.0 + rng.gauss(0.0, 0.01)]
        elif phase == 1:  # turning on the spot
            gyro = [10.0 + rng.gauss(0.0, 0.2), rng.gauss(0.0, 0.2), 25.0 + rng.gauss(0.0, 0.2)]
            accel = [0.02 * rng.gauss(0.0, 0.01), 0.1, 0.99]
        elif phase == 2:  # shaking harder than gravity alone
            gyro = [rng.gauss(0.0, 3.0) for _ in range(3)]
            accel = [rng.gauss(0.0, 0.4), rng.gauss(0.0, 0.4), 1.0 + rng.gauss(0.0, 0.4)]
        elif phase == 3:  # a reader stall: a long gap resets both filters
            yield (dt * 5.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            continue
        else:  # tilted, still again
            gyro = [rng.gauss(0.0, 0.05) for _ in range(3)]
            accel = [0.3, 0.0, 0.95]
        yield (dt, gyro, accel)


def run(filter_class):
    tilt_filter = filter_class()
    seen = []
    for dt, gyro, accel in gaussian_samples():
        tilt_filter.update(tuple(gyro), tuple(accel), dt)
        seen.append(
            (
                tilt_filter.up,
                tilt_filter.accel_g,
                tilt_filter.bias,
                tilt_filter.bias_known,
                tilt_filter.yaw_deg,
                getattr(tilt_filter, "restarts", 0),
            )
        )
    return seen


def test_the_two_filters_agree_sample_by_sample():
    alta = run(AltaFilter)
    backend = run(BackendFilter)
    for index, (ours, theirs) in enumerate(zip(alta, backend, strict=True)):
        for name, left, right in (
            ("up", ours[0], theirs[0]),
            ("accel_g", ours[1], theirs[1]),
            ("bias", ours[2], theirs[2]),
            ("bias_known", ours[3], theirs[3]),
            ("yaw_deg", ours[4], theirs[4]),
            ("restarts", ours[5], theirs[5]),
        ):
            assert left == right, f"sample {index}: {name} {left!r} != {right!r}"


def test_the_angles_agree_on_random_directions():
    rng = random.Random(11)
    for _ in range(SAMPLES):
        up = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
        assert alta_angles(up) == backend_angles(up)


def test_a_gap_starts_both_filters_again():
    alta = AltaFilter()
    backend = BackendFilter()
    for _ in range(150):  # settle: a still second so the offset is learned
        alta.update((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1 / 119.0)
        backend.update((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1 / 119.0)
    assert alta.bias_known and backend.bias_known
    for tilt_filter in (alta, backend):
        tilt_filter.update((30.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5.0)  # nobody looked for 5 s
    assert alta.bias_known is False and backend.bias_known is False
    assert alta.yaw_deg is None and backend.yaw_deg is None


@pytest.mark.parametrize("up", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
def test_the_convention_is_shared(up):
    assert alta_angles(up) == backend_angles(up)
