"""The quality bar of a teach recording: which position samples may be stored, and why not.

Pure rules plus the adapter that turns the sensor manager's GPS reading into a
``PositionSample``. A missing value is None all the way through; nothing here
replaces one with a number.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from typing import Any, NamedTuple

from ..core.simulation import is_simulation_mode
from ..models.teach import REJECTION_REASONS, PositionSample

PositionProvider = Callable[[], Awaitable[PositionSample | None]]

DEFAULT_MIN_SPACING_M = 0.25
DEFAULT_MAX_ACCURACY_M = 0.05
DEFAULT_FLOAT_MAX_ACCURACY_M = 0.20
DEFAULT_MAX_AGE_S = 2.0  # as position_max_age_s (config/limits.yaml) for missions

_FIXED = {"RTK_FIXED", "RTK_FIX", "FIXED"}
_FLOAT = {"RTK_FLOAT", "FLOAT"}


class Verdict(NamedTuple):
    """What the quality bar says about one sample."""

    reason: str | None  # a rejection reason code, or None when the sample is accepted
    quality: str  # ok | float | rejected | none
    cause: str  # a sentence fragment for the operator, without a full stop


def finite(value: Any) -> float | None:
    """The value as a finite float, or None. Never a substitute value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def judge(
    sample: PositionSample | None,
    *,
    allow_float: bool = False,
    max_accuracy_m: float = DEFAULT_MAX_ACCURACY_M,
    float_max_accuracy_m: float = DEFAULT_FLOAT_MAX_ACCURACY_M,
    max_age_s: float = DEFAULT_MAX_AGE_S,
) -> Verdict:
    """Apply the quality bar to one sample.

    Checked in this order, first failure wins:

    1. ``no_position``: no sample, latitude or longitude missing / not finite /
       out of range, or the receiver says the fix is unavailable.
    2. ``stale``: flagged stale, or older than ``max_age_s``.
    3. ``no_fix``: the RTK status is neither fixed nor float (single, DGPS, none, unknown).
    4. ``rtk_float``: RTK float while ``allow_float`` is off.
    5. ``accuracy_unknown``: no reported accuracy (or a negative / non-finite one).
    6. ``accuracy``: worse than ``max_accuracy_m`` (fixed) or ``float_max_accuracy_m`` (float).

    Steps 1 and 2 hold whatever the settings are.
    """
    lat = finite(sample.lat) if sample else None
    lon = finite(sample.lon) if sample else None
    if (
        sample is None
        or lat is None
        or lon is None
        or not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0)
    ):
        return Verdict("no_position", "none", "No GPS position")
    age = finite(sample.age_s)
    if sample.stale or sample.fix_state == "stale" or (age is not None and age > max_age_s):
        old = "" if age is None else f" ({age:.1f} s old)"
        return Verdict("stale", "rejected", f"The GPS position is stale{old}")
    if sample.fix_state == "unavailable":
        return Verdict("no_position", "none", "No GPS position")
    status = (sample.rtk_status or "").strip().upper().replace(" ", "_").replace("-", "_")
    is_float = status in _FLOAT
    if not is_float and status not in _FIXED:
        said = sample.rtk_status or "no RTK status"
        return Verdict("no_fix", "rejected", f"No RTK fix (the receiver reports {said})")
    if is_float and not allow_float:
        return Verdict("rtk_float", "rejected", "RTK float")
    accuracy = finite(sample.accuracy_m)
    if accuracy is None or accuracy < 0.0:
        return Verdict("accuracy_unknown", "rejected", "The GPS did not report its accuracy")
    limit = float_max_accuracy_m if is_float else max_accuracy_m
    kind = "RTK float" if is_float else "RTK fixed"
    if accuracy > limit:
        return Verdict(
            "accuracy",
            "rejected",
            f"{kind}, but the accuracy ({accuracy:.2f} m) is worse than the {limit:g} m limit",
        )
    return Verdict(None, "float" if is_float else "ok", f"{kind}, accuracy {accuracy:.2f} m")


def status_payload(
    rec: dict[str, Any] | None,
    points: list[dict[str, Any]],
    live: PositionSample | None,
    verdict: Verdict,
    settings: dict[str, Any],
    since: int = 0,
) -> dict[str, Any]:
    """The TeachStatus of the contract.

    Args:
        rec: header of the active recording, or None when idle.
        points: its stored points.
        live: the latest position sample (None when there is none).
        verdict: ``judge(live)`` under ``settings``.
        settings: the settings in force (the recording's, else the defaults).
        since: ``track`` carries the stored points with index >= since.
    """
    reason, grade, cause = verdict
    recording = rec is not None and rec["state"] == "recording"
    if reason is None:
        detail = cause + (
            ": points are recorded and flagged as float." if grade == "float" else "."
        )
    elif recording:
        detail = f"{cause}: points are not being recorded."
    else:
        detail = f"{cause}: a recording would not store points now."
    warning = None
    if rec is not None and rec["resumed_after_restart"]:
        warning = (
            "The backend restarted during this recording. It is paused: "
            "resume to continue the same track, or stop."
        )
    elif recording and reason is not None:
        wait = "RTK fixed" if reason in ("rtk_float", "no_fix") else "a better fix"
        warning = f"{cause}: points are not being recorded. Wait for {wait} or stop."
    elif rec is not None and rec["float_points"]:
        warning = (
            f"{rec['float_points']} point(s) were recorded with RTK float. "
            "They are less accurate than RTK fixed."
        )
    since = max(0, int(since))
    src = rec or {
        "points": 0,
        "float_points": 0,
        "distance_m": 0.0,
        "skipped_close": 0,
        "rejected": {"total": 0, "reasons": dict.fromkeys(REJECTION_REASONS, 0)},
    }
    return {
        "state": rec["state"] if rec else "idle",
        "recording_id": rec["id"] if rec else None,
        "kind": rec["kind"] if rec else None,
        "name": rec["name"] if rec else None,
        "started_at": rec["started_at"] if rec else None,
        "updated_at": rec["updated_at"] if rec else None,
        "points": src["points"],
        "float_points": src["float_points"],
        "distance_m": round(src["distance_m"], 3),
        "skipped_close": src["skipped_close"],
        "rejected": {
            "total": src["rejected"]["total"],
            "reasons": dict(src["rejected"]["reasons"]),
        },
        "last_rejection": rec["last_rejection"] if rec else None,
        "fix": {
            "rtk_status": live.rtk_status if live else None,
            "fix_state": live.fix_state if live else None,
            "accuracy_m": finite(live.accuracy_m) if live else None,
            "age_s": finite(live.age_s) if live else None,
            "stale": reason == "stale",
            "quality": grade,
            "detail": detail,
        },
        "warning": warning,
        "settings": dict(settings),
        "resumed_after_restart": bool(rec and rec["resumed_after_restart"]),
        "simulated": live.simulated if live else is_simulation_mode(),
        "track_from": since,
        "track": [[p["lat"], p["lon"], p.get("q", "fixed")] for p in points[since:]],
    }


def sensor_manager_provider(get_manager: Callable[[], Any]) -> PositionProvider:
    """A position provider over the sensor manager's public GPS read methods.

    ``get_manager`` returns the live ``SensorManager``, or None while there is none
    yet. ``read_gps`` hands out None for a missing or stale fix, never an old one.
    """

    async def read() -> PositionSample | None:
        gps = getattr(get_manager(), "gps", None)
        if gps is None:
            return None
        reading = await gps.read_gps()
        fix = gps.fix_status()
        state = fix.get("state")
        if reading is None:
            return PositionSample(fix_state=state, age_s=fix.get("age_s"), stale=state == "stale")
        return PositionSample(
            lat=reading.latitude,
            lon=reading.longitude,
            rtk_status=reading.rtk_status,
            accuracy_m=reading.accuracy,
            fix_state=state,
            age_s=reading.age_s if reading.age_s is not None else fix.get("age_s"),
            stale=state == "stale",
            simulated=state == "simulated",
            t=reading.timestamp.timestamp() if reading.timestamp else None,
        )

    return read


__all__ = [
    "DEFAULT_FLOAT_MAX_ACCURACY_M",
    "DEFAULT_MAX_ACCURACY_M",
    "DEFAULT_MAX_AGE_S",
    "DEFAULT_MIN_SPACING_M",
    "PositionProvider",
    "Verdict",
    "finite",
    "judge",
    "sensor_manager_provider",
    "status_payload",
]
