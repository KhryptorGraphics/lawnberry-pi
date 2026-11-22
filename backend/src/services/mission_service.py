import asyncio
import datetime
import logging

from fastapi import Depends

from ..models import NavigationMode
from ..models.mission import Mission, MissionReason, MissionStatus, MissionWaypoint
from ..safety.estop_handler import estop_active, latch_reason
from ..services.navigation_service import EngineNotRunning, NavigationService

logger = logging.getLogger(__name__)


class MissionNotFound(ValueError):
    """No mission with that id (HTTP 404)."""

    def __init__(self) -> None:
        super().__init__("Mission not found.")


class MissionRefused(ValueError):
    """The action is refused in the current state (HTTP 409). ``reason`` says why."""

    def __init__(self, reason: MissionReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


class MissionService:
    def __init__(self, navigation_service: NavigationService):
        self.nav_service = navigation_service
        self.missions: dict[str, Mission] = {}
        self.mission_statuses: dict[str, MissionStatus] = {}
        self.mission_tasks: dict[str, asyncio.Task] = {}

    async def create_mission(self, name: str, waypoints: list[MissionWaypoint]) -> Mission:
        # Your geofence validation logic here
        # For example:
        # if not self.nav_service.are_waypoints_in_geofence(waypoints):
        #     raise ValueError("One or more waypoints are outside the geofence.")

        mission = Mission(
            name=name,
            waypoints=waypoints,
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        self.missions[mission.id] = mission
        self.mission_statuses[mission.id] = MissionStatus(mission_id=mission.id, status="idle")
        return mission

    def _drive_refusal(self, mission: Mission, index: int, verb: str) -> MissionRefused | None:
        """Why the mission may not drive from waypoint ``index`` now; None when it may.

        One set of checks for a start and a resume, made before any state
        changes and before the route answers the operator.
        """
        if estop_active():
            return MissionRefused(
                MissionReason.ESTOP,
                f"Emergency stop active - clear it before {verb.rstrip('e')}ing a mission.",
            )
        previous = self.mission_tasks.get(mission.id)
        if previous is not None and not previous.done():
            # A paused loop exits up to one control period later; two tasks must
            # never drive the levers at once.
            detail = (
                "Mission is still stopping - try again in a moment."
                if self.mission_statuses[mission.id].status == "paused"
                else "Mission is already running."
            )
            return MissionRefused(MissionReason.INVALID_STATE, detail)
        unauthorized = self.nav_service.authorization_blocker()
        if unauthorized:
            return MissionRefused(MissionReason.NOT_AUTHORIZED, f"Cannot {verb}: {unauthorized}.")
        engine = self.nav_service.engine_blocker()
        if engine:
            return MissionRefused(MissionReason.ENGINE_NOT_RUNNING, f"Cannot {verb}: {engine}.")
        blocker = self.nav_service.mission_path_blocker(mission, index)
        if blocker:
            return MissionRefused(MissionReason.GEOFENCE, f"Cannot {verb}: {blocker}.")
        return None

    async def start_mission(self, mission_id: str):
        if mission_id not in self.missions:
            raise MissionNotFound

        mission = self.missions[mission_id]
        refusal = self._drive_refusal(mission, 0, "start")
        if refusal:
            raise refusal
        self.mission_statuses[mission_id] = MissionStatus(
            mission_id=mission.id, status="running", current_waypoint_index=0
        )

        task = asyncio.create_task(self.nav_service.execute_mission(mission))
        self.mission_tasks[mission_id] = task

        # Monitor task completion
        task.add_done_callback(self._mission_completed_callback(mission_id))

    def _mission_completed_callback(self, mission_id: str):
        def callback(task: asyncio.Task, mid=mission_id):
            try:
                task.result()
                if self.mission_statuses[mid].status == "running":
                    self.mission_statuses[mid].status = "completed"
                    self.mission_statuses[mid].completion_percentage = 100
            except asyncio.CancelledError:
                # An E-stop cancels the task but parks the mission as "paused".
                if self.mission_statuses[mid].status == "running":
                    self.mission_statuses[mid].status = "aborted"
            except Exception as e:
                status = self.mission_statuses[mid]
                status.status = "failed"
                status.failure_reason = (
                    MissionReason.ENGINE_NOT_RUNNING
                    if isinstance(e, EngineNotRunning)
                    else MissionReason.ERROR
                )
                status.reason_detail = str(e)
                logger.error("Mission %s failed: %s", mid, e)
            finally:
                # Only drop our own entry: a resume may already have replaced it.
                if self.mission_tasks.get(mid) is task:
                    del self.mission_tasks[mid]

        return callback

    def _status_or_404(self, mission_id: str) -> MissionStatus:
        if mission_id not in self.mission_statuses:
            raise MissionNotFound
        return self.mission_statuses[mission_id]

    async def pause_mission(self, mission_id: str):
        status = self._status_or_404(mission_id)
        if status.status != "running":
            raise MissionRefused(
                MissionReason.INVALID_STATE, f"Mission is not running (it is {status.status})."
            )
        self._pause(status, MissionReason.OPERATOR, "Paused by the operator.")

    def pause_unauthorized(self, mission_id: str) -> None:
        """Park a running mission whose tractor lost its authorisation (drive loop)."""
        status = self.mission_statuses.get(mission_id)
        if status is not None and status.status == "running":
            self._pause(
                status,
                MissionReason.NOT_AUTHORIZED,
                "Paused: the tractor's authorisation was revoked. Authorise it, then resume.",
            )

    def _pause(self, status: MissionStatus, reason: MissionReason, detail: str) -> None:
        status.status = "paused"
        status.pause_reason = reason
        status.reason_detail = detail
        self._save_waypoint(status)
        if status.mission_id in self.mission_tasks:
            # Pausing is handled by the navigation service by changing the mode
            self.nav_service.navigation_state.navigation_mode = NavigationMode.PAUSED

    async def resume_mission(self, mission_id: str):
        status = self._status_or_404(mission_id)
        if status.status != "paused":
            raise MissionRefused(
                MissionReason.INVALID_STATE, f"Mission is not paused (it is {status.status})."
            )
        mission = self.missions[mission_id]
        resume_index = status.current_waypoint_index or 0
        # Every refusal comes before any state change; it is recorded as the
        # reason the mission is still paused.
        refusal = self._drive_refusal(mission, resume_index, "resume")
        if refusal:
            status.pause_reason = MissionReason.RESUME_REFUSED
            status.reason_detail = str(refusal)
            raise refusal
        status.status = "running"
        status.pause_reason = status.reason_detail = None
        self.nav_service.navigation_state.navigation_mode = NavigationMode.AUTO

        # Continue at the saved waypoint, blade off until the mower is back on it.
        task = asyncio.create_task(
            self.nav_service.execute_mission(
                mission, start_index=resume_index, blade_off_until_start=True
            )
        )
        self.mission_tasks[mission_id] = task
        task.add_done_callback(self._mission_completed_callback(mission_id))

    def _save_waypoint(self, status: MissionStatus) -> None:
        """Remember where the mission stopped, so a resume continues from there."""
        # Past the final waypoint the index equals the waypoint count; a resume
        # then continues at the final one (it is there already) and completes.
        index = self.nav_service.navigation_state.current_waypoint_index
        mission = self.missions.get(status.mission_id)  # must never raise: E-stop path
        if mission is not None and mission.waypoints:
            index = min(index, len(mission.waypoints) - 1)
        status.current_waypoint_index = index

    def halt_for_estop(self) -> None:
        """Park every running mission; called synchronously from the E-stop latch.

        The mission becomes ``paused`` and its task is cancelled, so nothing
        commands the levers again when the latch is cleared. Only an explicit
        ``resume_mission`` / ``start_mission`` (refused while latched) restarts it.
        """
        for mission_id, status in self.mission_statuses.items():
            if status.status != "running":
                continue
            status.status = "paused"
            why = latch_reason() or "unknown"
            status.pause_reason = (
                MissionReason.GEOFENCE if why.startswith("geofence") else MissionReason.ESTOP
            )
            status.reason_detail = f"Emergency stop ({why})."
            self._save_waypoint(status)
            task = self.mission_tasks.get(mission_id)
            if task is not None and not task.done():
                task.cancel()
        if any(s.status == "paused" for s in self.mission_statuses.values()):
            self.nav_service.navigation_state.navigation_mode = NavigationMode.PAUSED

    async def abort_mission(self, mission_id: str):
        status = self._status_or_404(mission_id)
        status.status = "aborted"
        status.pause_reason = None
        status.reason_detail = "Aborted by the operator."
        if mission_id in self.mission_tasks:
            self.mission_tasks[mission_id].cancel()
            del self.mission_tasks[mission_id]
        await self.nav_service.stop_navigation()

    async def get_mission_status(self, mission_id: str) -> MissionStatus:
        status = self._status_or_404(mission_id)

        if status.status == "running":
            nav_state = self.nav_service.navigation_state
            status.current_waypoint_index = nav_state.current_waypoint_index
            if len(nav_state.planned_path) > 0:
                status.completion_percentage = (
                    nav_state.current_waypoint_index / len(nav_state.planned_path)
                ) * 100
            else:
                status.completion_percentage = 0

        return status

    async def list_missions(self) -> list[Mission]:
        return list(self.missions.values())


# Dependency injection
_mission_service_instance = None


def get_mission_service(
    nav_service: NavigationService = Depends(NavigationService.get_instance),  # noqa: B008
) -> "MissionService":
    global _mission_service_instance
    if _mission_service_instance is None:
        _mission_service_instance = MissionService(nav_service)
    return _mission_service_instance


def current_mission_service() -> "MissionService | None":
    """Return the active MissionService singleton if one has been created (via
    the API's dependency injection), else None.

    Lets background consumers such as the telemetry WebSocket hub read live
    mission progress without forcing creation or needing a NavigationService
    for FastAPI dependency injection.
    """
    return _mission_service_instance


async def build_jobs_progress_payload(
    service: "MissionService | None",
) -> dict[str, object]:
    """Build the ``jobs.progress`` WebSocket payload from live mission state.

    Replaces the former random stub in the telemetry hub with real progress:
    the first running (else paused) mission's completion percentage and status,
    or an idle payload when nothing is active.

    ``current_job`` is the mission's name. Reconciling it with the separate
    Planning-job store (the frontend matches ``jobs.progress`` to a Planning
    job by name) is best-effort until missions and planning jobs share an
    identity; ``remaining_time_min`` is not tracked yet and is reported as 0
    (the dashboard hides it when zero).
    """
    idle: dict[str, object] = {
        "current_job": "",
        "progress_percent": 0.0,
        "remaining_time_min": 0,
        "status": "idle",
        "source": "idle",
    }
    if service is None:
        return idle

    # Prefer a running mission; fall back to a paused one.
    active_id: str | None = None
    for mission_id, mission_status in service.mission_statuses.items():
        if mission_status.status == "running":
            active_id = mission_id
            break
        if mission_status.status == "paused" and active_id is None:
            active_id = mission_id
    if active_id is None:
        return idle

    status = await service.get_mission_status(active_id)
    mission = service.missions.get(active_id)
    ui_status = (
        "running"
        if status.status == "running"
        else "paused"
        if status.status == "paused"
        else "idle"
    )
    return {
        "current_job": mission.name if mission is not None else active_id,
        "progress_percent": round(float(status.completion_percentage or 0.0), 1),
        "remaining_time_min": 0,
        "status": ui_status,
        "source": "mission",
    }
