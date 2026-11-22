"""The fix gate and the heading of NavigationService: what counts as a usable position
and heading, when a loss pauses a mission, and the heading block every payload carries.

Moved unchanged out of ``navigation_service.py``; the methods run on NavigationService.
"""

import logging
from collections import deque
from typing import Any

from ..nav.fix_limits import FixLimits
from ..nav.heading_estimator import (
    Motion,
    classify_levers,
)

logger = logging.getLogger(__name__)


def _loss_kind(reason: Any) -> str:
    return "heading" if str(reason) == "heading_unavailable" else "position"


class FixGateMixin:
    """Fix expiry, the loss gate with hysteresis, and the estimator-backed heading."""

    def _expire_fix(self) -> None:
        """Set a heading / position that is older than its limit to None.

        Called wherever either is read to gate or report, so a loss shows even
        when the feed itself has died and nothing calls ``update_navigation_state``.
        """
        now = self._clock()
        for field, stamp, limit in (
            ("heading", self._heading_at, self.heading_max_age_s),
            ("current_position", self._position_at, self.position_max_age_s),
        ):
            if getattr(self.navigation_state, field) is None:
                continue
            if stamp is None:
                # ponytail: a value nobody fed (assigned straight onto the state,
                # which only the test rigs do) is trusted on a service that was
                # NEVER fed. Drop this branch when the rigs use a sensor feed.
                if not self._fed:
                    continue
            elif now - stamp <= limit:
                continue
            logger.warning("Navigation: %s is stale (limit %.1f s); now unknown", field, limit)
            setattr(self.navigation_state, field, None)

    def _reset_fix_gate(self) -> None:
        self._loss: deque[tuple[float, float, str]] = deque()  # (when, seconds lost, kind)
        self._lost_at: float | None = None  # the previous tick, if the fix was missing
        self._lost_kind: str | None = None  # "position" or "heading"
        self._good_since: float | None = None  # set by the first good tick after a loss
        self._last_missing: dict[str, tuple[Any, str]] = {}  # kind -> latest blocker

    def _grace_for(self, reason: Any) -> float:
        """Seconds a lost fix of this kind is held at neutral before the mission pauses."""
        if _loss_kind(reason) == "heading":
            return self.sensor_loss_grace_s
        return self.fix_limits().position_grace_s

    def fix_limits(self) -> FixLimits:
        """Accuracy limit and position grace now in force (saved GPS policy, else config)."""
        return self._fix_limits_cache.get(
            self._clock(), self.position_max_accuracy_m, self.sensor_loss_grace_s
        )

    def _fix_gate(self) -> tuple[bool, tuple["MissionReason", str] | None]:  # noqa: F821
        """One drive-loop tick: (may drive now, why the mission must pause now or None).

        Hysteresis, so a fix that flaps faster than the grace neither drives in
        between nor waits for ever: every loss restarts the hold-off, and the
        time lost inside the sliding window adds up towards the pause. A lost or
        degraded position pauses after the position grace (the saved GPS policy's
        ``max_fix_age_s`` when there is one), a lost heading after ``sensor_loss_grace_s``.
        """
        now = self._clock()
        missing = self.fix_blocker()
        limits = self.fix_limits()
        kind = None if missing is None else _loss_kind(missing[0])
        if self._lost_at is not None and self._lost_kind is not None:
            self._loss.append((now, now - self._lost_at, self._lost_kind))
        self._lost_at, self._lost_kind = (now, kind) if missing else (None, None)
        window = max(
            self.fix_loss_window_s, 3.0 * max(self.sensor_loss_grace_s, limits.position_grace_s)
        )
        while self._loss and now - self._loss[0][0] > window:
            self._loss.popleft()
        if missing:
            self._last_missing[kind] = missing
            self._good_since = None
        elif self._last_missing and self._good_since is None:
            self._good_since = now
        for lost_kind, grace in (
            ("position", limits.position_grace_s),
            ("heading", self.sensor_loss_grace_s),
        ):
            if sum(sec for _, sec, k in self._loss if k == lost_kind) >= grace:
                return False, self._last_missing.get(lost_kind)
        if missing:
            return False, None
        if self._good_since is not None and now - self._good_since < self.fix_holdoff_s:
            return False, None
        return True, None

    def fix_blocker(self) -> tuple["MissionReason", str] | None:  # noqa: F821
        """Why a mission may not drive for lack of a position or a heading; None when it may.

        Missing means never seen OR older than its limit (``_expire_fix``). A position
        whose reported accuracy is worse than the limit in force (``fix_limits``) is
        missing too. The heading is the estimator's (``nav/heading_estimator.py``) and,
        when there is none, the detail says what the operator can do.
        """
        from ..models.mission import MissionReason

        self._expire_fix()
        if self.navigation_state.current_position is None:
            return MissionReason.POSITION_UNAVAILABLE, "the mower's position is unknown"
        limit = self.fix_limits().max_accuracy_m
        accuracy = self._position_accuracy
        if accuracy is not None and accuracy > limit:
            return (
                MissionReason.POSITION_UNAVAILABLE,
                f"the GPS accuracy ({accuracy:.2f} m) is worse than the {limit:g} m limit",
            )
        if self.navigation_state.heading is None:
            why = self._heading_est.reason or "no heading yet"
            return (
                MissionReason.HEADING_UNAVAILABLE,
                f"the mower's heading is unknown. {why}".rstrip("."),
            )
        return None

    # ------------------------------------------------------------------ heading

    def _commanded_motion(self) -> Motion:
        """What the levers command now, whoever commanded it (UNKNOWN when unreadable)."""
        from .tractor_service import get_tractor_service

        try:
            tractor = get_tractor_service()
            if not tractor.enabled:
                return Motion.UNKNOWN
            state = tractor.state
            return classify_levers(state.left_lever, state.right_lever, self._heading.cfg)
        except Exception:  # a lever state that cannot be read is never guessed
            return Motion.UNKNOWN

    def _refresh_heading(self, now: float) -> None:
        """Ask the estimator and publish the answer; a service nobody fed is left alone."""
        if not self._fed:
            return
        self._heading.note_motion(now, self._commanded_motion())
        est = self._heading.estimate(now, self.heading_max_age_s)
        self._heading_est = est
        state = self.navigation_state
        state.heading_source, state.heading_uncertainty_deg = est.source, est.uncertainty_deg
        state.heading_age_s, state.heading_reason = est.age_s, est.reason
        if est.valid:
            state.heading, self._heading_at = est.heading_deg, now
        else:
            state.heading = None

    def heading_report(self) -> dict[str, Any]:
        """The heading block every position payload carries: value, source, uncertainty, why not."""
        self._expire_fix()
        est, heading = self._heading_est, self.navigation_state.heading
        if heading is not None:
            return {
                "heading": round(heading, 1),
                "heading_source": est.source if est.valid else "unknown",
                "heading_uncertainty_deg": None
                if est.uncertainty_deg is None
                else round(est.uncertainty_deg, 1),
                "heading_age_s": None if est.age_s is None else round(est.age_s, 1),
                "heading_reason": None,
            }
        stale = est.valid  # the estimator was happy at its last tick; the feed has since stopped
        return {
            "heading": None,
            "heading_source": "none",
            "heading_uncertainty_deg": None,
            "heading_age_s": None,
            "heading_reason": "the sensor feed stopped: no heading for over "
            f"{self.heading_max_age_s:g} s"
            if stale
            else est.reason or "no heading yet",
        }
