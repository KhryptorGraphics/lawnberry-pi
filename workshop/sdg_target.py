"""Which classes an SDG run may spawn, and how far from the camera.

Split out of ``isaac_sdg.py`` because that module imports USD and Replicator at import time,
so its selection rule cannot be tested off the render host. The rule itself is the part that
decides whether a run produces the imagery it was asked for: a filter that silently drops a
name renders 200 empty frames and looks like it worked.
"""

from __future__ import annotations

from collections.abc import Iterable


def select_classes(known: Iterable[str], wanted: str | None) -> list[str]:
    """The classes a run may spawn: every known class, or exactly the names asked for.

    ``wanted`` is the CLI's comma-separated list. An unknown name is refused with the known
    set in the message, because dropping it would turn a typo into a run that renders nothing
    and reports success.
    """
    available = sorted(set(known))
    if not wanted:
        return available
    asked = [name.strip() for name in wanted.split(",") if name.strip()]
    unknown = [name for name in asked if name not in available]
    if unknown:
        raise ValueError(f"unknown class(es) {', '.join(unknown)}; known: {', '.join(available)}")
    return [name for name in available if name in asked]


def distance_limits(low: float, high: float) -> tuple[float, float]:
    """The spawn-distance window, refused when inverted or non-positive.

    The window decides label yield as much as the class filter: the camera sits 0.8 m up and
    looks 5-20 degrees down, so an object 15 m out is a few pixels on the horizon and the
    annotator drops it.
    """
    if low <= 0 or high <= 0:
        raise ValueError(f"distances must be positive, got {low}..{high}")
    if high < low:
        raise ValueError(f"max distance {high} is below the minimum {low}")
    return float(low), float(high)


__all__ = ["distance_limits", "select_classes"]
