"""Autonomous mowing orchestration.

Turns the operator's map zones into a real mowing run by building a coverage
path and driving it through the existing mission pipeline
(``MissionService`` -> ``NavigationService.execute_mission`` -> motors). Holds
the currently-active autonomous mission so the operator can pause/resume/stop and
poll progress.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import HTTPException

from ..core.off_loop import Lane
from ..models.mission import MissionReason, MissionWaypoint
from ..nav.zone_coverage import mission_plan
from .mission_service import MissionRefused, driver_label, get_mission_service
from .navigation_service import NavigationService

logger = logging.getLogger(__name__)

_PLANS = Lane("mow-plan")  # up to seconds of geometry; not on the event loop


class AutonomyService:
    def __init__(self) -> None:
        self._mission_id: str | None = None

    def _mission_service(self):
        # Prime the shared mission-service singleton with a real nav service so the
        # status that execute_mission updates is the one we poll here.
        return get_mission_service(NavigationService.get_instance())

    def _active_id(self, mission_service) -> str | None:
        """The mission that is driving now, else the one this service last started."""
        driver = mission_service.driver()
        return driver if driver in mission_service.missions else self._mission_id

    @staticmethod
    def _rejected(mission_id: str | None, mode: str, exc: Exception) -> dict[str, Any]:
        return {
            "status": "rejected",
            "mode": mode,
            "mission_id": mission_id,
            "detail": str(exc),
            "reason": getattr(exc, "reason", None),
        }

    async def start(
        self,
        zone_ids: list[str] | None = None,
        waypoints: Any = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Begin an autonomous run: a coverage mow of the selected (or all) zones, or,
        when ``waypoints`` is given (a taught path's, as saved in its planning job), that
        path exactly. ``waypoints`` that is not None is never replaced by a coverage
        path: empty or malformed, the start is refused.

        Either way the run is a mission started by ``MissionService.start_mission``,
        with every gate it has (E-stop, one driver, authorisation, engine running, RTK
        position, heading, boundary and exclusions on every leg). Refused while this
        service's own run is running or paused (a double click must not create a
        second mission), and by the mission service while anything else is driving.
        """
        mission_service = self._mission_service()
        own = mission_service.mission_statuses.get(self._mission_id or "")
        if own is not None and own.status in {"running", "paused"}:
            refusal = MissionRefused(
                MissionReason.ANOTHER_MISSION_ACTIVE,
                f"The autonomous run {self._mission_id} is {own.status} - stop it first.",
            )
            return self._rejected(self._mission_id, (await self.status())["mode"], refusal)
        mission = plan = None
        try:
            if waypoints is None:
                waypoints, plan = await _PLANS.run(mission_plan, zone_ids)
                name = "autonomous-mow"
            elif not isinstance(waypoints, list):
                raise ValueError("The job's waypoints are not a list.")
            else:
                waypoints = [MissionWaypoint.model_validate(w) for w in waypoints]
            mission = await mission_service.create_mission(
                name=name or "taught-path", waypoints=waypoints
            )
            await mission_service.start_mission(mission.id)
        except ValueError as exc:  # refused, e.g. E-stop latched, or no waypoints
            if mission is not None:  # a refused start leaves no mission behind
                mission_service.missions.pop(mission.id, None)
                mission_service.mission_statuses.pop(mission.id, None)
            return self._rejected(None, "idle", exc)
        self._mission_id = mission.id
        return {
            "status": "started",
            "mode": "autonomous",
            "mission_id": mission.id,
            "waypoint_count": len(waypoints),
            "detail": None if plan is None else plan.summary(),
        }

    async def stop(self) -> dict[str, Any]:
        """Stop whatever is driving (any mission, the AI loop, a return) and return to idle."""
        mission_service = self._mission_service()
        nav = NavigationService.get_instance()
        mid = self._active_id(mission_service)
        targets = {m for m, task in mission_service.mission_tasks.items() if not task.done()}
        if self._mission_id in mission_service.mission_statuses:
            targets.add(self._mission_id)
        for target in targets:
            try:
                await mission_service.abort_mission(target)
            except Exception:
                logger.exception("Autonomy stop: aborting mission %s failed", target)
        if nav.ai_driving():
            await nav.stop_ai_navigation()
        await nav.stop_return_home()  # also one that is still being planned
        await nav.safe_stop("autonomy_stop")  # also when nothing was found driving
        self._mission_id = None
        return {"status": "stopped", "mode": "idle", "mission_id": mid}

    async def pause(self) -> dict[str, Any]:
        nav = NavigationService.get_instance()
        if nav.returning_home():
            # A return has no paused state: whoever asks for a pause gets the mower stopped.
            await nav.stop_return_home()
            return {
                "status": "stopped",
                "mode": (await self.status())["mode"],
                "mission_id": self._mission_id,
                "detail": "The return to base was stopped. It has no pause: start it again.",
            }
        mid = self._active_id(self._mission_service())
        if not mid:
            return {"status": "idle", "mode": "idle", "mission_id": None}
        self._mission_id = mid
        try:
            await self._mission_service().pause_mission(mid)
        except Exception as exc:
            # Never report "paused" for a pause that did not happen.
            return self._rejected(mid, (await self.status())["mode"], exc)
        return {"status": "paused", "mode": "paused", "mission_id": mid}

    async def resume(self) -> dict[str, Any]:
        if not self._mission_id:
            return {"status": "idle", "mode": "idle", "mission_id": None}
        try:
            await self._mission_service().resume_mission(self._mission_id)
        except Exception as exc:
            # Never report "running" for a resume that was refused (e.g. E-stop latched).
            return self._rejected(self._mission_id, "paused", exc)
        return {"status": "running", "mode": "autonomous", "mission_id": self._mission_id}

    async def return_to_base(self) -> dict[str, Any]:
        """Drive the mower to the Home saved on the map, blade off (ruling R7).

        Only this call starts a return: no mission end, battery or weather event does.
        Refused (HTTP 409) while a mission or the AI loop is driving: it used to replace
        the running mission's path, which then ended "completed" part-way. The route
        module is not this service's, so the refusal is raised here. Every other refusal
        answers ``status: rejected`` with its reason; ``status()`` follows the run.
        """
        driver = self._mission_service().driver()
        if driver is not None:
            what = driver_label(driver)
            raise HTTPException(
                status_code=409,
                detail=f"Cannot return to base: {what} is driving - stop it first.",
            )
        nav = NavigationService.get_instance()
        try:
            await nav.return_home()
        except MissionRefused as exc:
            return self._rejected(self._mission_id, "idle", exc)
        return {
            "status": "returning",
            "mode": "return_home",
            "mission_id": self._mission_id,
            "detail": nav.return_home_report()["detail"],
        }

    async def status(self) -> dict[str, Any]:
        mission_service = self._mission_service()
        mission_status: str | None = None
        completion = 0.0
        mid = self._active_id(mission_service)
        if mid and mid in mission_service.mission_statuses:
            st = await mission_service.get_mission_status(mid)
            mission_status = st.status
            completion = float(st.completion_percentage or 0.0)
        nav = NavigationService.get_instance()
        returning = nav.returning_home()
        active = mission_status in {"running", "paused"}
        if returning:
            mode = "return_home"
        elif mission_status == "running":
            mode = "autonomous"
        elif mission_status == "paused":
            mode = "paused"
        else:
            mode = "idle"
        return {
            "mode": mode,
            "active": active or returning,
            "mission_id": mid if active else None,
            "mission_status": mission_status,
            "completion_percentage": completion,
            "return_home": nav.return_home_report(),
            "obstacle_hold": nav.obstacle_hold_report(),
        }


autonomy_service = AutonomyService()


def get_autonomy_service() -> AutonomyService:
    return autonomy_service
