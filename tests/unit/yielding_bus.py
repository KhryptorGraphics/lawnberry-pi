"""A PCA9685 stand-in whose write really suspends (review 2).

The SIM PCA9685 write returns without yielding, which hides interleavings.
Tests that depend on timing use this bus.
"""

import asyncio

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
