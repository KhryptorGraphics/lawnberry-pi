"""Where the machine is, for the fence and the steering, once its antenna is measured.

``nav/pose_tracker.py`` holds the position, ``nav/outline_fence.py`` the fence and
``nav/path_follower.py`` the steering; this part feeds them from the navigation state and the
levers. The methods run on NavigationService.
"""

from dataclasses import replace
from typing import Any

from ..nav.fence_limits import SPEED_ERROR_SHARE
from ..nav.geofence_validator import Pose
from ..nav.heading_estimator import HeadingEstimate, norm360
from ..nav.path_follower import PathFollower


class PoseMixin:
    """The machine's pose, what the fence asks of it, and the line it drives on."""

    def _position_now(self) -> tuple[float, float] | None:
        """(lat, lon) of the mower: its turning point now, carried on from the last fix, or
        with the antenna not measured the antenna's last fix."""
        here = self.navigation_state.current_position
        if here is None:
            return None
        if self._pose.at_turning_point and self.navigation_state.heading is not None:
            return self._pose.here()
        return here.latitude, here.longitude

    def _fence_pose(self) -> Pose | None:
        """What the fence needs to lay the machine's outline on the map; None: it cannot."""
        heading = self.navigation_state.heading
        if heading is None or not self._pose.at_turning_point:
            return None
        now = self._clock()
        # A mower that is faster than its levers say needs more room, never less for a slow
        # one. Levers that cannot be read are taken as full speed: more room again.
        speeds = self._wheel_speeds() or (self.max_speed, self.max_speed)
        left, right = (v * max(1.0, self._pose.scale) for v in speeds)
        if left * right < 0.0:
            self._turned_at = now
        turned = self._turned_at
        return Pose(
            heading,
            left,
            right,
            drift_m=SPEED_ERROR_SHARE * self._pose.carried_m,
            turning=turned is not None and now - turned <= self.fence.reaction_s,
        )

    def _outline_path_blocker(self, points: list[Any], waypoints: list, index: int) -> str | None:
        """``mission_path_blocker`` for a mower whose outline can be laid on the map."""
        heading = self.navigation_state.heading
        if heading is None or not self._pose.at_turning_point:
            return "the mower's heading is unknown, and the fence check needs it"
        found = self.load_containment().path_blocker(
            points,
            [self._leg_speed(wp) for wp in waypoints[index:]],
            heading,
            self.approach_min_speed,
        )
        if found is None:
            return None
        leg, why = found
        if leg == 0:
            return f"the transit to the saved waypoint {why}"
        return f"the leg from waypoint {index + leg} to {index + leg + 1} {why}"

    def _follow(self, waypoints: list) -> PathFollower | None:
        """The path from here over these waypoints as a line to drive on; None for a mower
        that heads for each waypoint instead (its antenna is not measured)."""
        if not (self.fence.follows_line and self._pose.at_turning_point):
            return None
        here = self._position_now()
        if here is None:
            return None
        points = [here, *((wp.lat, wp.lon) for wp in waypoints)]
        return PathFollower(points, self.pivot_enter_deg, self.fence.outline.track_m)

    def _room_to_turn(self) -> bool:
        """The circle the machine sweeps is free here. Beside the fence it is not: the plan
        never turns there, so a mower that would have to has lost its line."""
        return self._containment is None or self._containment.may_turn(*self._position_now())

    def _checked_compass(self, est: HeadingEstimate) -> HeadingEstimate:
        """The fence of a measured mower rests on its heading: take off what the compass was
        wrong by on the last straight stretch, and do not trust one that is far off: its error
        is another one in every direction it faces."""
        wrong, limit = self._heading.compass_error(), 2.0 * self.fence.heading_error_deg
        if est.heading_deg is None:
            return est
        if abs(wrong) <= limit:
            return replace(est, heading_deg=norm360(est.heading_deg - wrong))
        return HeadingEstimate(
            None,
            None,
            "none",
            None,
            f"No heading: the compass and the direction of travel are {abs(wrong):.0f} degrees "
            f"apart (limit {limit:g}). Check the compass and its mounting, then drive the mower "
            "forward a few metres in a straight line by hand.",
        )

    def _wheel_speeds(self) -> tuple[float, float] | None:
        """Ground speeds (m/s) the levers command, left and right; None when unreadable."""
        from .tractor_service import get_tractor_service

        try:
            state = get_tractor_service().state
            return state.left_lever * self.max_speed, state.right_lever * self.max_speed
        except Exception:
            return None
