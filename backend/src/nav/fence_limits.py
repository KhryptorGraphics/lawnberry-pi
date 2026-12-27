"""The fence distances every check shares, from ``config/limits.yaml`` with this mower's
measurements (``config/limits.local.yaml``) over it.

One helper, so the per-tick containment check, the start/resume leg validation, the
coverage planner's inset and the teach review cannot drift apart. The mower's *position* is
the GPS antenna's, or the turning point's once the antenna's place is measured
(``mower_outline``).

* ``margin_at(speed)``: how far that position must stay from every edge at a commanded
  ground speed, whichever way the mower faces: the machine's reach from it, plus the
  clearance its outline keeps (``geofence_margin_m``), plus the distance covered in
  ``geofence_reaction_s`` at that speed: the mower must be told to stop while it still has
  room to do so. So it also holds for a turn on the spot (speed 0).
* ``coverage_inset_m(speed)``: how far inside the boundary (and off every exclusion zone)
  the planner keeps a path the mower may turn on: that margin plus the worst turn overshoot
  simulated for the turn in use (``coverage_turn``) and the antenna's own swing in a turn.
* ``body(speed)``: with a measured antenna a mower that drives is checked with its outline at
  its heading instead (``outline_fence``), widened by the errors of both.

Every value is an assumption until it is measured on the mower
(``docs/heading-and-fix-rules.md``). Pure: no service imports.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any

import yaml

from ..core.config_loader import local_limits
from .mower_outline import MowerOutline

logger = logging.getLogger(__name__)

# Ground speed of a generated coverage mission: zone_coverage's default 50 % of
# NavigationService.max_speed (0.8 m/s at full lever, uncalibrated).
MAX_SPEED_MPS = 0.8
COVERAGE_SPEED_MPS = 0.4
TURN_MODES = ("pivot", "arc")
SPEED_ERROR_SHARE = 0.25  # of the way covered since the last fix


def load_limits() -> dict[str, Any]:
    """``config/limits.yaml`` as a dict ({} when missing or unreadable: defaults apply), with the
    measurements of ``limits.local.yaml`` over it (none when that file cannot be used)."""
    path = os.path.join(os.getenv("LAWNBERRY_CONFIG_DIR", "config"), "limits.yaml")
    try:
        with open(path) as fh:
            limits = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        limits = {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s: %s; using the default limits", path, exc)
        limits = {}
    measured = local_limits(path)
    return {**limits, **measured} if measured else limits


def fence_margin_m(base_m: float, speed_mps: float, reaction_s: float) -> float:
    """The standing margin plus the distance travelled in ``reaction_s`` at ``speed_mps``."""
    return max(0.0, base_m) + abs(speed_mps) * max(0.0, reaction_s)


@dataclass(frozen=True)
class FenceLimits:
    clearance_m: float = 0.5  # geofence_margin_m: what the outline of a standing mower keeps
    outline: MowerOutline = field(default_factory=MowerOutline)
    # geofence_reaction_s: ASSUMED time from the stop command to standstill, as distance
    # at the commanded speed. TO MEASURE on the mower (lever lag, hydrostat run-on).
    reaction_s: float = 1.0
    turn: str = "pivot"  # coverage_turn: how a mission makes a large heading change
    # Worst excursion past the planned path in closed-loop simulation (lever lag 0-1.5 s),
    # rounded up: coverage_turn_overshoot_m (pivot in place) / _arc_m (arc turns).
    turn_overshoot_m: float = 0.2
    turn_overshoot_arc_m: float = 0.7
    # waypoint_tolerance_m: how close counts as reached. The mower turns there, so each
    # leg starts up to this far off its line. None: 0.2 m with pivot turns (it stops on
    # the spot), 0.5 m with arcs (an arc cannot hit a smaller circle and would orbit it).
    waypoint_tolerance_m: float | None = None
    pivot_enter_deg: float = 25.0  # a bend in the path sharper than this is a stop and a turn
    # With a measured antenna the fence holds for a heading this wrong and a position this
    # wrong: geofence_heading_error_deg, geofence_position_error_m. A heading that says itself
    # that it is less certain is a missing heading.
    heading_error_deg: float = 5.0
    position_error_m: float = 0.05
    # coverage_tracking_error_m: room the edge laps leave for steering, beyond both errors.
    # The worst of the closed-loop simulation, rounded up.
    tracking_error_m: float = 0.15

    @property
    def follows_line(self) -> bool:
        """The mower steers along the line between its waypoints with its turning point, and
        the fence is checked with its outline (else: for any heading)."""
        return self.outline.measured and self.turn == "pivot"

    @property
    def reach_m(self) -> float:
        """No part of the machine is farther from the mower's position than this."""
        return self.outline.reach_m

    @property
    def swing_m(self) -> float:
        """How far the mower's position moves sideways in a turn on the spot."""
        return self.outline.swing_m

    @property
    def pose_error_m(self) -> float:
        """How wrong the turning point may be: the fix, and the arm to it at a wrong heading."""
        arm = self.outline.antenna_offset_m or 0.0
        return self.position_error_m + arm * math.sin(math.radians(self.heading_error_deg))

    @property
    def arrival_radius_m(self) -> float:
        if self.waypoint_tolerance_m is not None:
            return self.waypoint_tolerance_m
        return 0.5 if self.turn == "arc" else 0.2

    @property
    def margin_m(self) -> float:
        """How far a mower that stands still or pivots keeps its position from every edge."""
        error = self.pose_error_m if self.outline.measured else 0.0
        return self.reach_m + self.clearance_m + error

    @property
    def blind_margin_m(self) -> float:
        """``margin_m`` for the antenna's position when the heading is not known."""
        return self.outline.blind_reach_m + self.clearance_m

    def margin_at(self, speed_mps: float) -> float:
        """The margin at a commanded ground speed (0 for a pivot or a standstill)."""
        return fence_margin_m(self.margin_m, speed_mps, self.reaction_s)

    def coverage_inset_m(self, speed_mps: float = COVERAGE_SPEED_MPS) -> float:
        """How far inside the fence the planner keeps a path driven at ``speed_mps``."""
        over = self.turn_overshoot_arc_m if self.turn == "arc" else self.turn_overshoot_m
        # An antenna that swings in a turn starts the next leg that far beside its line, and
        # up to one arrival radius more when it was not back on it at the last waypoint.
        beside = self.swing_m + self.arrival_radius_m if self.swing_m else 0.0
        return self.margin_at(speed_mps) + over + beside

    def body(self, speed_mps: float) -> list[tuple[float, float]]:
        """The outline of a driving mower with its heading error and its way to a stop.

        Between two fixes, a second apart, the position is carried on with a speed that is
        known to about a quarter: that much farther along it may be.
        """
        way = abs(speed_mps) * (self.reaction_s + SPEED_ERROR_SHARE)
        return self.outline.body(self.heading_error_deg, way)

    @classmethod
    def from_limits(cls, limits: dict[str, Any]) -> FenceLimits:
        """Defaults overridden by the keys present in ``limits``; a bad value keeps the default."""

        def number(key: str, default: float) -> float:
            try:
                return max(0.0, float(limits.get(key, default)))
            except (TypeError, ValueError):
                return default

        turn = str(limits.get("coverage_turn", cls.turn)).strip().lower()
        return cls(
            clearance_m=number("geofence_margin_m", cls.clearance_m),
            outline=MowerOutline.from_limits(limits),
            reaction_s=number("geofence_reaction_s", cls.reaction_s),
            turn=turn if turn in TURN_MODES else cls.turn,
            turn_overshoot_m=number("coverage_turn_overshoot_m", cls.turn_overshoot_m),
            turn_overshoot_arc_m=number("coverage_turn_overshoot_arc_m", cls.turn_overshoot_arc_m),
            waypoint_tolerance_m=number("waypoint_tolerance_m", 0.0) or None,
            pivot_enter_deg=number("pivot_enter_deg", cls.pivot_enter_deg),
            heading_error_deg=number("geofence_heading_error_deg", cls.heading_error_deg),
            position_error_m=number("geofence_position_error_m", cls.position_error_m),
            tracking_error_m=number("coverage_tracking_error_m", cls.tracking_error_m),
        )

    @classmethod
    def load(cls) -> FenceLimits:
        return cls.from_limits(load_limits())


__all__ = [
    "COVERAGE_SPEED_MPS",
    "MAX_SPEED_MPS",
    "SPEED_ERROR_SHARE",
    "TURN_MODES",
    "FenceLimits",
    "fence_margin_m",
    "load_limits",
]
