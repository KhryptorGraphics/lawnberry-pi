"""The fence distances every check shares, from ``config/limits.yaml``.

One helper, so the per-tick containment check, the start/resume leg validation, the
coverage planner's inset and the teach review cannot drift apart:

* ``margin_at(speed)``: the margin in force at a commanded ground speed. The base margin
  (``geofence_margin_m``) plus the distance covered in ``geofence_reaction_s`` at that
  speed: the mower must be told to stop while it still has room to do so.
* ``coverage_inset_m(speed)``: how far inside the boundary (and off every exclusion zone)
  the planner keeps its passes: that margin plus the worst turn overshoot simulated for
  the turn in use (``coverage_turn``).

Every value is an assumption until it is measured on the mower
(``docs/heading-and-fix-rules.md``). Pure: no service imports.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Ground speed of a generated coverage mission: zone_coverage's default 50 % of
# NavigationService.max_speed (0.8 m/s at full lever, uncalibrated).
MAX_SPEED_MPS = 0.8
COVERAGE_SPEED_MPS = 0.4
TURN_MODES = ("pivot", "arc")


def load_limits() -> dict[str, Any]:
    """``config/limits.yaml`` as a dict; {} when it is missing or unreadable (defaults apply)."""
    path = os.path.join(os.getenv("LAWNBERRY_CONFIG_DIR", "config"), "limits.yaml")
    try:
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s: %s; using the default limits", path, exc)
        return {}


def fence_margin_m(base_m: float, speed_mps: float, reaction_s: float) -> float:
    """Base margin plus the distance travelled in ``reaction_s`` at ``speed_mps``."""
    return max(0.0, base_m) + abs(speed_mps) * max(0.0, reaction_s)


@dataclass(frozen=True)
class FenceLimits:
    margin_m: float = 0.5  # geofence_margin_m: the margin of a mower that stands still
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

    @property
    def arrival_radius_m(self) -> float:
        if self.waypoint_tolerance_m is not None:
            return self.waypoint_tolerance_m
        return 0.5 if self.turn == "arc" else 0.2

    def margin_at(self, speed_mps: float) -> float:
        """The margin in force at a commanded ground speed (0 for a pivot or a standstill)."""
        return fence_margin_m(self.margin_m, speed_mps, self.reaction_s)

    def coverage_inset_m(self, speed_mps: float = COVERAGE_SPEED_MPS) -> float:
        """How far inside the fence the planner keeps a path driven at ``speed_mps``."""
        over = self.turn_overshoot_arc_m if self.turn == "arc" else self.turn_overshoot_m
        return self.margin_at(speed_mps) + over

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
            margin_m=number("geofence_margin_m", cls.margin_m),
            reaction_s=number("geofence_reaction_s", cls.reaction_s),
            turn=turn if turn in TURN_MODES else cls.turn,
            turn_overshoot_m=number("coverage_turn_overshoot_m", cls.turn_overshoot_m),
            turn_overshoot_arc_m=number("coverage_turn_overshoot_arc_m", cls.turn_overshoot_arc_m),
            waypoint_tolerance_m=number("waypoint_tolerance_m", 0.0) or None,
        )

    @classmethod
    def load(cls) -> FenceLimits:
        return cls.from_limits(load_limits())


__all__ = [
    "COVERAGE_SPEED_MPS",
    "MAX_SPEED_MPS",
    "TURN_MODES",
    "FenceLimits",
    "fence_margin_m",
    "load_limits",
]
