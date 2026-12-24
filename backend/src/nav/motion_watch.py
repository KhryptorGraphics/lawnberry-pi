"""Does the mower do what its levers ask? One that is told to move and does not is stuck.

Nothing measures the wheels: a lever command is a wish. A mower in a hole, on wet grass or with
its drive released keeps its blade over one spot while the drive loop goes on commanding.
``MotionWatch`` compares the command in force with the way covered (told to drive) or the turn
made (told to turn on the spot) over the last seconds, and says when nothing comes of it.

It counts the time between two measurements, never the time without one: in a GPS gap it waits.
Neutral levers start it again from zero, so a hold, a pause and the wait for a fix do not count.

The limits come from the simulated mower (``tests/unit/nav_rig5.py``) and are not measured on
the real one, like the 0.8 m/s at full lever they are compared with.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import Any

from ..models.tractor_control import LEVER_NEUTRAL_EPS
from .heading_estimator import EARTH_R_M, wrap180

# How far back the watch looks, and so the time a stuck mower drives on. The wheels lag the
# levers by up to 1.5 s, and four seconds are four positions of a GPS that gives one a second.
STALL_S = 4.0
# The way that counts as driving, in accuracies of the position and at least 4 accuracies of an
# RTK fix (3 cm). Two positions of a parked mower rarely differ by more (1 in 60), and one that
# does only delays the stop by a reading.
ACCURACY_FACTOR = 4.0
MIN_TRAVEL_M = 0.12
# Below this share of the commanded speed a mower is stuck. In the simulation one that brings a
# fifth of it (a slope, wet grass) always finishes, noise and lag included. The slower the
# command, the further back the watch looks: 12 s at the 0.1 m/s of an approach.
MIN_SPEED_SHARE = 0.1
# The turn that counts as turning: well above the heading's drift (0.1 degree/s). The slowest
# turn the drive loop commands is 9 degrees/s; one that comes out as 1 degree/s is left alone.
MIN_TURN_DEG = 4.0


def _way_covered(ways: list[complex]) -> float:
    return abs(ways[-1] - ways[0])


def _widest_turn(ways: list[float]) -> float:
    """The full swing: a mower that turns past its bearing and back again does turn."""
    return max(ways) - min(ways)


class _Window:
    """What came of the last stretch of commanded time: metres (complex, east + north) or
    degrees."""

    def __init__(self, progress: Callable[[list], float]) -> None:
        self._progress = progress
        self.share = 0.0  # commanded time, 1.0 is a full window
        self.seconds = 0.0
        self.way: complex = 0.0
        self._samples = deque([(self.share, self.seconds, self.way)])

    def add(self, seconds: float, allowed_s: float, step: complex, need: float) -> float | None:
        """Add one measurement. The seconds without progress if the window is full and less
        than ``need`` came of it, else None."""
        self.share += seconds / allowed_s
        self.seconds += seconds
        self.way += step
        self._samples.append((self.share, self.seconds, self.way))
        while self.share - self._samples[1][0] >= 1.0:
            self._samples.popleft()
        share, since, _ = self._samples[0]
        if self.share - share < 1.0 or self._progress([s[2] for s in self._samples]) >= need:
            return None
        return self.seconds - since


class MotionWatch:
    """``update`` once per drive tick, with the levers that were in force since the last one."""

    def __init__(self, max_speed_mps: float) -> None:
        self.max_speed_mps = max_speed_mps
        self._restart()

    def _restart(self) -> None:
        self._drive, self._turn = _Window(_way_covered), _Window(_widest_turn)
        self._position: Any = None  # the newest measurements and when they were made
        self._position_at = self._heading_at = self._heading = 0.0

    def update(
        self,
        left: float,
        right: float,
        position: Any,
        position_at: float,
        accuracy_m: float | None,
        heading_deg: float,
        heading_at: float,
    ) -> str | None:
        """Why the mower counts as stuck now, for the operator; None while it does not.

        ``position_at`` and ``heading_at`` are the times the two were measured.
        """
        if max(abs(left), abs(right)) <= LEVER_NEUTRAL_EPS:
            self._restart()
            return None
        last, self._position = self._position, position
        drove_s, self._position_at = position_at - self._position_at, position_at
        turned_s, self._heading_at = heading_at - self._heading_at, heading_at
        turned, self._heading = wrap180(heading_deg - self._heading), heading_deg
        if last is None:
            return None
        ahead = abs(left + right) / 2.0
        if ahead <= LEVER_NEUTRAL_EPS:
            # Told to turn on the spot. The antenna swings with it: that is no way covered.
            stalled_s = (
                self._turn.add(turned_s, STALL_S, turned, MIN_TURN_DEG) if turned_s > 0 else None
            )
            asked = "turn but has not turned"
        else:
            need_m = max(MIN_TRAVEL_M, ACCURACY_FACTOR * (accuracy_m or 0.0))
            allowed_s = max(STALL_S, need_m / (MIN_SPEED_SHARE * ahead * self.max_speed_mps))
            step = _metres(last, position)
            stalled_s = self._drive.add(drove_s, allowed_s, step, need_m) if drove_s > 0 else None
            asked = "drive but has not moved"
        if stalled_s is None:
            return None
        return f"the mower was told to {asked} for {stalled_s:.0f} s"


def _metres(a: Any, b: Any) -> complex:
    """The way from ``a`` to ``b``: metres east + north as one complex number."""
    k = math.radians(EARTH_R_M)
    east = (b.longitude - a.longitude) * k * math.cos(math.radians(a.latitude))
    return complex(east, (b.latitude - a.latitude) * k)
