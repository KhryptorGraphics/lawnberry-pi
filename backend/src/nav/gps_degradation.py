"""GPS Degradation Handler (T063)

Monitors GPS quality and triggers graceful degradation to MANUAL mode when:
- Reported accuracy exceeds 5 meters, or
- GPS signal appears lost for more than 10 seconds

This module is SIM_MODE-safe and only manipulates the in-memory RobotState.
It does not own any hardware resources. It should be started during app
startup and stopped during shutdown.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.off_loop import Latest, store
from ..core.robot_state_manager import get_robot_state_manager
from ..models.robot_state import NavigationMode
from .fix_limits import MAX_ACCURACY_CAP_M


@dataclass
class GPSDegradationConfig:
    max_accuracy_m: float = 5.0
    max_fix_age_s: float = 10.0
    check_interval_s: float = 1.0


# --- Persisted operator policy (gps_policy_v2.json) -----------------------------------------

GPS_POLICY_FILE = "gps_policy_v2.json"
GPS_POLICY_LIMITS: dict[str, dict[str, Any]] = {
    # Capped: the old 50 m upper bound made the mission's accuracy gate effectively off.
    "max_accuracy_m": {"min": 0.05, "max": MAX_ACCURACY_CAP_M, "default": 2.0, "unit": "m"},
    "max_fix_age_s": {"min": 1.0, "max": 120.0, "default": 10.0, "unit": "s"},
}


@dataclass(frozen=True)
class GPSPolicy:
    max_accuracy_m: float = 2.0
    max_fix_age_s: float = 10.0
    enabled: bool = True
    updated_at: str | None = None


class GPSPolicyError(ValueError):
    """A rejected policy update; ``errors`` is a list of ``{"field", "message"}``."""

    def __init__(self, errors: list[dict[str, str]]):
        super().__init__(errors[0]["message"])
        self.errors = errors


def _policy_path() -> Path:
    return Path(os.getenv("LAWNBERRY_DATA_DIR", "./data")) / GPS_POLICY_FILE


def _field_problem(key: str, value: Any) -> str | None:
    """Why ``value`` is not acceptable for ``key`` (None when it is)."""
    if key == "enabled":
        return None if isinstance(value, bool) else "enabled must be true or false."
    lim = GPS_POLICY_LIMITS[key]
    is_num = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not is_num or not math.isfinite(value) or not lim["min"] <= value <= lim["max"]:
        return f"{key} must be a number from {lim['min']} to {lim['max']} {lim['unit']}."
    return None


def load_gps_policy() -> GPSPolicy:
    """The saved policy; defaults for a missing/corrupt file and for any invalid field.

    Never raises: the monitor calls this every tick.
    """
    try:
        data = json.loads(_policy_path().read_text())
    except (OSError, ValueError):
        return GPSPolicy()
    if not isinstance(data, dict):
        return GPSPolicy()
    base = GPSPolicy()
    values: dict[str, Any] = {}
    saved = data.get("max_accuracy_m")
    if isinstance(saved, (int, float)) and not isinstance(saved, bool):
        # A file saved before the cap existed is capped on load, not thrown away.
        data["max_accuracy_m"] = min(saved, MAX_ACCURACY_CAP_M)
    for key in ("max_accuracy_m", "max_fix_age_s", "enabled"):
        if key in data and _field_problem(key, data[key]) is None:
            values[key] = bool(data[key]) if key == "enabled" else float(data[key])
        else:
            values[key] = getattr(base, key)
    updated = data.get("updated_at")
    return GPSPolicy(**values, updated_at=updated if isinstance(updated, str) else None)


def save_gps_policy(changes: dict[str, Any]) -> GPSPolicy:
    """Validate ``changes``, merge over the saved policy and write it atomically.

    Raises ``GPSPolicyError`` for an unknown key or a bad value (nothing is written) and
    ``OSError`` when the file cannot be written (the previous file is left intact).
    """
    errors = [
        {"field": key, "message": f"Unknown setting '{key}'."}
        for key in changes
        if key not in ("max_accuracy_m", "max_fix_age_s", "enabled")
    ]
    errors += [
        {"field": key, "message": problem}
        for key, value in changes.items()
        if key in ("max_accuracy_m", "max_fix_age_s", "enabled")
        and (problem := _field_problem(key, value))
    ]
    if errors:
        raise GPSPolicyError(errors)
    cur = load_gps_policy()
    policy = GPSPolicy(
        max_accuracy_m=float(changes.get("max_accuracy_m", cur.max_accuracy_m)),
        max_fix_age_s=float(changes.get("max_fix_age_s", cur.max_fix_age_s)),
        enabled=bool(changes.get("enabled", cur.enabled)),
        updated_at=_dt.datetime.now(_dt.UTC).isoformat(),
    )
    path = _policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".gps_policy_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(policy.__dict__, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return policy


class GPSDegradationMonitor:
    """Periodic monitor for GPS quality with mode fallback.

    If the robot is in AUTONOMOUS mode and GPS quality degrades beyond
    acceptable thresholds, switch to MANUAL mode. EMERGENCY_STOP transitions
    are handled elsewhere (e.g., geofence enforcer).

    Without an explicit ``config`` the thresholds and the on/off switch are re-read from
    the saved policy (``load_gps_policy``) on every tick, so a change applies at the next
    tick with no restart. A disk that answers late does not delay the check: it uses the policy
    read last. An explicit ``config`` is used as given and never re-read.
    """

    def __init__(self, config: GPSDegradationConfig | None = None):
        self._explicit = config is not None
        self.cfg = config or GPSDegradationConfig()
        self._task: asyncio.Task | None = None
        self._stopping = asyncio.Event()
        self._saved_policy = Latest(store, load_gps_policy, GPSPolicy())

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._stopping.clear()
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stopping.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=self.cfg.check_interval_s * 2)
            except Exception:
                # Best-effort shutdown
                pass
            self._task = None

    async def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                self._tick(None if self._explicit else await self._saved_policy.get())
            except Exception:
                # Do not crash on monitoring exceptions
                pass
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=self.cfg.check_interval_s)
            except TimeoutError:
                continue

    def _effective(self, policy: GPSPolicy | None) -> tuple[bool, float, float]:
        """(enabled, max_accuracy_m, max_fix_age_s) for this tick."""
        if self._explicit:
            return True, self.cfg.max_accuracy_m, self.cfg.max_fix_age_s
        policy = policy or load_gps_policy()
        return policy.enabled, policy.max_accuracy_m, policy.max_fix_age_s

    def _tick(self, policy: GPSPolicy | None = None) -> None:
        """One check, with ``policy`` or the saved one (which reads the file here)."""
        enabled, max_accuracy_m, max_fix_age_s = self._effective(policy)
        if not enabled:
            return
        mgr = get_robot_state_manager()
        st = mgr.get_state()

        # Only enforce degradation during autonomous operation
        if st.navigation_mode != NavigationMode.AUTONOMOUS:
            return

        now = _dt.datetime.now(_dt.UTC)
        last = st.last_updated

        # Accuracy threshold
        accuracy = st.position.accuracy_m
        if accuracy is not None and accuracy > max_accuracy_m:
            st.navigation_mode = NavigationMode.MANUAL
            st.touch()
            return

        # Fix age threshold (if last state update older than limit)
        if last and (now - last).total_seconds() > max_fix_age_s:
            st.navigation_mode = NavigationMode.MANUAL
            st.touch()


__all__ = [
    "GPS_POLICY_FILE",
    "GPS_POLICY_LIMITS",
    "GPSDegradationConfig",
    "GPSDegradationMonitor",
    "GPSPolicy",
    "GPSPolicyError",
    "load_gps_policy",
    "save_gps_policy",
]
