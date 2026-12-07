"""The limits that decide when a mission's position is too degraded to drive on.

One source of truth, with a fixed precedence:

1. A SAVED, ENABLED GPS policy (``/settings/gps-policy``, ``gps_policy_v2.json``) sets
   ``max_accuracy_m`` and the time a lost or degraded position is held at neutral before
   the mission pauses (``max_fix_age_s``).
2. Otherwise ``config/limits.yaml`` (``position_max_accuracy_m``, ``sensor_loss_grace_s``).

Neither source can set an accuracy limit above ``MAX_ACCURACY_CAP_M``, and no accuracy
limit admits a fix that is not RTK: that is a separate test in the fix gate
(``navigation_fix.fix_blocker``, ``autonomy_min_fix``).

A policy never loosens how old a sample may be before it is treated as missing
(``position_max_age_s`` / ``heading_max_age_s``) or the hold-off after a loss: those
stay in ``config/limits.yaml``. The policy file is read at most once per second, not on
every drive tick.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

POLICY_CACHE_S = 1.0
# The loosest accuracy limit any source may set. This is a mower with blades: a fix worse
# than 2 m cannot keep it on a lawn, and the old 50 m bound switched the gate off.
MAX_ACCURACY_CAP_M = 2.0
# ``limits.yaml`` ``rtk_max_correction_age_s`` when the file does not set it: RTK corrections
# known to be older than this back neither the typical RTK accuracy figure (``nmea_feed``) nor
# autonomous motion (``navigation_fix.fix_blocker``).
RTK_MAX_CORRECTION_AGE_S = 30.0


def rtk_max_correction_age_s(limits: dict | None = None) -> float:
    """The one RTK correction-age limit, from ``limits`` or ``config/limits.yaml``."""
    if limits is None:
        from .fence_limits import load_limits

        limits = load_limits()
    return float(limits.get("rtk_max_correction_age_s", RTK_MAX_CORRECTION_AGE_S))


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
            accuracy, grace, source = policy.max_accuracy_m, policy.max_fix_age_s, "policy"
        else:
            accuracy, grace, source = config_accuracy_m, config_grace_s, "config"
        return FixLimits(min(accuracy, MAX_ACCURACY_CAP_M), grace, source)

    def invalidate(self) -> None:
        self._loaded_at = None


class CorrectionAgeLimit:
    """``rtk_max_correction_age_s`` from ``config/limits.yaml``, read again when it changes.

    The GPS driver (``nmea_feed``) and the navigation service each hold one, so an edited limit
    applies within ``POLICY_CACHE_S`` without a restart: the file is read at most that often.
    """

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._read_at: float | None = None
        self._value = RTK_MAX_CORRECTION_AGE_S

    def get(self) -> float:
        now = self._clock()
        if self._read_at is None or not 0.0 <= now - self._read_at < POLICY_CACHE_S:
            self._value, self._read_at = rtk_max_correction_age_s(), now
        return self._value
