"""The limits that decide when a mission's position is too degraded to drive on.

One source of truth, with a fixed precedence:

1. A SAVED, ENABLED GPS policy (``/settings/gps-policy``, ``gps_policy_v2.json``) sets
   ``max_accuracy_m`` and the time a lost or degraded position is held at neutral before
   the mission pauses (``max_fix_age_s``).
2. Otherwise ``config/limits.yaml`` (``position_max_accuracy_m``, ``sensor_loss_grace_s``).

A policy never loosens how old a sample may be before it is treated as missing
(``position_max_age_s`` / ``heading_max_age_s``) or the hold-off after a loss: those
stay in ``config/limits.yaml``. The policy file is read at most once per second, not on
every drive tick.
"""

from __future__ import annotations

from dataclasses import dataclass

POLICY_CACHE_S = 1.0


@dataclass(frozen=True)
class FixLimits:
    max_accuracy_m: float  # a reported accuracy worse than this is too degraded to drive on
    position_grace_s: float  # lost/degraded position held at neutral this long, then paused
    source: str  # "policy" or "config"


class FixLimitsCache:
    """``FixLimits`` from the saved policy or the config defaults, policy file cached."""

    def __init__(self) -> None:
        self._loaded_at: float | None = None
        self._policy = None

    def get(self, now: float, config_accuracy_m: float, config_grace_s: float) -> FixLimits:
        if self._loaded_at is None or not 0.0 <= now - self._loaded_at < POLICY_CACHE_S:
            from .gps_degradation import load_gps_policy

            self._policy, self._loaded_at = load_gps_policy(), now
        policy = self._policy
        # ``updated_at`` is only set by a save: an unsaved default must not loosen the config.
        if policy is not None and policy.enabled and policy.updated_at:
            return FixLimits(policy.max_accuracy_m, policy.max_fix_age_s, "policy")
        return FixLimits(config_accuracy_m, config_grace_s, "config")

    def invalidate(self) -> None:
        self._loaded_at = None
