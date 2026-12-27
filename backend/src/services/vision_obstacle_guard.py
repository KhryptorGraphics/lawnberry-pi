"""The navigation-level vision obstacle guard: the Thor's depth as a speed cap or a hold.

This is the third layer's *only* authority, and it is deliberately the weakest kind there is:
it may slow an autonomous run or hold it, and nothing else. It cannot stop the mower -- that is
the ToF obstacle guard and the E-stop, which stay independent (``safety/obstacle_stop.py``) --
and it cannot raise a speed: :class:`CompositeObstacleGuard` takes the *stricter* of the two
verdicts, so a vision "clear" never overrides a ToF hold.

The verdict comes from the nearest obstacle the Thor reports, run through the same
stopping-distance model the ToF guard uses (``safety/stopping_distance.py``), with the result's
own age as extra latency: an old result is worth less speed, not the same speed. The distance
that counts is past the mower's front edge (``mount.front_edge_m``): the camera stands behind
and above it.

Fail open, on purpose. No result, a stale result, a result without usable depth, or a guard
switched off in ``config/stereo.yaml`` all produce "no verdict": the ToF guard alone then
decides. A vision layer that failed closed would stop the mower whenever the Thor rebooted or
the link dropped, which is worse than the layer not existing. No verdict too while the front
edge is unmeasured, or while the Thor's mount numbers are not the Pi's (both say so in
``reasons``): a distance from the wrong place is no distance.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.site import Site, site
from ..models.safety_limits import ObstacleStopLimits
from ..models.thor_stereo import ThorMount, ThorStereoResult
from ..safety.obstacle_stop import MANUAL_SOURCES
from ..safety.stopping_distance import StoppingDistanceModel
from .thor_stereo_wiring import StereoGuardConfig, StereoMountConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VisionAssessment:
    """One verdict, in the shape both the navigation gate and the tractor limiter read.

    The obstacle it came from was admitted by the Thor's own geometry
    (``obstacles.min_cells``), not by a confidence score: ``score`` on a reported cluster is
    its cell *fill* inside the cluster's box, so a low value means a sparse cluster, not an
    uncertain one. ``guard.min_score`` therefore defaults to 0.0 and admits every cluster the
    Thor admitted; it is a filter an operator can tighten, never a probability threshold.
    """

    hold: bool
    speed_cap_mps: float | None
    lever_cap: float | None
    reasons: tuple[str, ...] = ()
    #: ToF sources without usable data. The vision layer adds none: it fails open.
    faults: tuple[str, ...] = ()
    #: How far away the obstacle that holds is. Not compared: a moving distance logs nothing new.
    obstacle_m: float | None = field(default=None, compare=False)


_NO_VERDICT = VisionAssessment(False, None, None, ())


class _StereoStatus(Protocol):
    def status(self) -> dict[str, Any]: ...

    def latest(self) -> ThorStereoResult | None: ...


def _layer() -> str:
    """How a reason names this layer: "thor stereo" as always, else by the GPU machine's name."""
    name = site().gpu_host_name
    return f"{'thor' if name == Site.gpu_host_name else name} stereo"


def _no_verdict_because(reason: str) -> VisionAssessment:
    return VisionAssessment(False, None, None, (f"{_layer()}: no verdict: {reason}",))


def _mount_difference(mine: StereoMountConfig, theirs: ThorMount | None) -> str | None:
    """Why the Thor's distances cannot be read with this Pi's mount; None when they can."""
    gpu = site().gpu_host_name
    if theirs is None:
        return (
            f"the {gpu} does not say which mount numbers it used "
            "(reinstall its service: scripts/install_thor_stereo.sh)"
        )
    differences = []
    for name in StereoMountConfig.model_fields:
        thor, pi = getattr(theirs, name), getattr(mine, name)
        if thor is None or pi is None or not math.isclose(thor, pi, abs_tol=5e-4):
            shown = ["not set" if value is None else str(value) for value in (thor, pi)]
            differences.append(f"{name}: {gpu} {shown[0]}, Pi {shown[1]}")
    if not differences:
        return None
    return (
        f"the {gpu} and the Pi hold different mount numbers ({'; '.join(differences)}): "
        "run scripts/stereo_geometry.py on both and restart their services"
    )


class VisionObstacleGuard:
    """Turns the Thor's nearest obstacle into a cap, or into a hold when it is too close."""

    def __init__(
        self,
        service: _StereoStatus,
        limits: ObstacleStopLimits,
        cfg: StereoGuardConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.service = service
        self.model = StoppingDistanceModel(limits)
        self.cfg = cfg
        self._clock = clock
        self.last: VisionAssessment = _NO_VERDICT

    def applies_to(self, source: str) -> bool:
        """Autonomous sources always; a person's only with ``guard.apply_to_manual``."""
        return bool(self.cfg.apply_to_manual) or source not in MANUAL_SOURCES

    def assess(self) -> VisionAssessment:
        """The verdict now; never raises (a broken result is no verdict, not a hold).

        A cluster is ranged when its ``score`` reaches ``guard.min_score`` and its distance is
        positive. ``score`` is the cluster's cell fill, not a confidence, so with the default
        ``min_score`` of 0.0 every cluster the Thor admitted is used; the filter exists only
        so an operator can ignore sparse clusters on purpose. The Thor's ``distance_m`` is from
        the GNSS antenna; what counts is what is left of it past the front edge, and an obstacle
        at or behind that edge is at 0 m.
        """
        if not self.cfg.enabled:
            return self._remember(_NO_VERDICT)
        mount = self.cfg.mount
        if mount.front_edge_m is None:
            return self._remember(
                _no_verdict_because(
                    "the mower's front edge is not measured (mount.front_edge_m in this Pi's "
                    "config/stereo.local.yaml)"
                )
            )
        try:
            status = self.service.status()
            latest = self.service.latest()
        except Exception:
            logger.exception("%s stereo: status failed; no vision verdict", site().gpu_host_name)
            return self._remember(_NO_VERDICT)
        age_ms = status.get("age_ms")
        if not status.get("online") or not isinstance(age_ms, int | float) or latest is None:
            return self._remember(_NO_VERDICT)
        if age_ms > self.cfg.max_age_s * 1000.0:
            return self._remember(_NO_VERDICT)
        difference = _mount_difference(mount, latest.mount)
        if difference is not None:
            return self._remember(_no_verdict_because(difference))
        if not status.get("depth_valid"):
            return self._remember(_NO_VERDICT)
        obstacles = [
            obstacle
            for obstacle in status.get("obstacles") or []
            if float(obstacle.get("score") or 0.0) >= self.cfg.min_score
            and float(obstacle.get("distance_m") or 0.0) > 0.0
        ]
        if not obstacles:
            return self._remember(_NO_VERDICT)
        nearest = min(float(obstacle["distance_m"]) for obstacle in obstacles)
        ahead = max(0.0, nearest - mount.forward_offset_m - mount.front_edge_m)
        cap = self.model.max_speed_for_range(ahead, extra_latency_s=float(age_ms) / 1000.0)
        where = f"{_layer()}: obstacle {ahead:.2f} m ahead of the front edge"
        if cap <= 0.0:
            return self._remember(VisionAssessment(True, 0.0, 0.0, (where,), obstacle_m=ahead))
        return self._remember(
            VisionAssessment(
                False,
                cap,
                self.model.lever_fraction(cap),
                (f"{where}, cap {cap:.2f} m/s",),
            )
        )

    def status(self) -> dict[str, Any]:
        """What ``GET /api/v2/ai/detectors`` shows for the guard: the verdict now, and the mount
        numbers this Pi holds beside the ones the Thor's newest result was made with."""
        verdict = self.assess()
        try:
            latest = self.service.latest()
        except Exception:
            latest = None
        thor = None if latest is None else latest.mount
        return {
            "enabled": bool(self.cfg.enabled),
            "hold": verdict.hold,
            "speed_cap_mps": verdict.speed_cap_mps,
            "lever_cap": verdict.lever_cap,
            "reasons": list(verdict.reasons),
            "applies_to_manual": bool(self.cfg.apply_to_manual),
            "mount": self.cfg.mount.model_dump(),
            "thor_mount": None if thor is None else thor.model_dump(),
        }

    def _remember(self, assessment: VisionAssessment) -> VisionAssessment:
        if assessment != self.last:
            gpu = site().gpu_host_name
            if assessment.hold:
                logger.warning("%s stereo guard: %s", gpu, "; ".join(assessment.reasons))
            elif assessment.reasons:
                # A reason without a cap is something to fix, not a measurement.
                level = logging.WARNING if assessment.lever_cap is None else logging.INFO
                logger.log(level, "%s stereo guard: %s", gpu, "; ".join(assessment.reasons))
            elif self.last.hold or self.last.reasons:
                logger.info("%s stereo guard: no verdict (the ToF guard alone decides)", gpu)
        self.last = assessment
        return assessment


class CompositeObstacleGuard:
    """The ToF guard and the vision guard as one limiter: the stricter verdict wins.

    ``hold`` is OR (either one holds), the caps are the lower of the two, and the reasons are
    both, so a log line says which layer acted. A vision "clear" therefore never loosens a ToF
    hold: the caps can only come down. The silent sensors are the ToF guard's; the obstacle's
    distance is the nearer of the two.
    """

    def __init__(self, primary: Any, vision: Any) -> None:
        self.primary = primary
        self.vision = vision

    def applies_to(self, source: str) -> bool:
        return bool(self.primary.applies_to(source)) or bool(self.vision.applies_to(source))

    def assess(self) -> VisionAssessment:
        first = self.primary.assess()
        second = self.vision.assess()
        return VisionAssessment(
            hold=bool(first.hold) or bool(second.hold),
            speed_cap_mps=_lower(first.speed_cap_mps, second.speed_cap_mps),
            lever_cap=_lower(first.lever_cap, second.lever_cap),
            reasons=tuple(first.reasons) + tuple(second.reasons),
            faults=tuple(first.faults),
            obstacle_m=_lower(first.obstacle_m, second.obstacle_m),
        )


def _lower(left: float | None, right: float | None) -> float | None:
    values = [float(value) for value in (left, right) if value is not None]
    return min(values) if values else None


# ------------------------------------------------------------------- process-wide

_guard: VisionObstacleGuard | None = None


def set_vision_obstacle_guard(guard: VisionObstacleGuard | None) -> None:
    """Install the process-wide guard (the lifespan does this once)."""
    global _guard
    _guard = guard


def get_vision_obstacle_guard() -> VisionObstacleGuard | None:
    """The process-wide guard, or None before the lifespan installs one."""
    return _guard


__all__ = [
    "CompositeObstacleGuard",
    "VisionAssessment",
    "VisionObstacleGuard",
    "get_vision_obstacle_guard",
    "set_vision_obstacle_guard",
]
