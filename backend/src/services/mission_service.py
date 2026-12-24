import asyncio
import datetime
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends

from ..models import NavigationMode
from ..models.mission import (
    Mission,
    MissionReason,
    MissionStatus,
    MissionWaypoint,
    ObstacleHold,
)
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


@dataclass(frozen=True)
class MissionEvent:
    """One lifecycle step of a mission, stamped when it happened (not when it is handled)."""

    kind: str  # started | paused | resumed | completed | aborted | failed
    mission_id: str
    at: datetime.datetime  # UTC
    reason: MissionReason | None = None  # paused: the pause reason; failed: the failure reason
    detail: str | None = None  # the operator's sentence
    waypoint_index: int | None = None


MissionListener = Callable[[MissionEvent], None]
_GLOBAL_LISTENERS: list[MissionListener] = []


def add_mission_listener(listener: MissionListener) -> None:
    """Notify ``listener`` of every mission's events, whichever MissionService emits them.

    Module level because a consumer (the job-history recorder) starts before the lazily
    created MissionService exists. The listener must be fast and never block: see
    ``MissionService._notify``.
    """
    if listener not in _GLOBAL_LISTENERS:
        _GLOBAL_LISTENERS.append(listener)


def remove_mission_listener(listener: MissionListener) -> None:
    if listener in _GLOBAL_LISTENERS:
        _GLOBAL_LISTENERS.remove(listener)


def _dispatch(listeners: list[MissionListener], event: MissionEvent) -> None:
    """Call each listener; one that raises is logged and never reaches the mission path."""
    for listener in listeners:
        try:
            result = listener(event)
            if inspect.isawaitable(result):  # listeners are synchronous: never awaited here
                logger.error("Mission listener %r returned an awaitable; ignored", listener)
                if inspect.iscoroutine(result):
                    result.close()
        except Exception:
            logger.exception("Mission listener %r failed on %s", listener, event.kind)


AI_DRIVER = "ai"  # what ``MissionService.driver()`` answers while the AI loop drives
HOME_DRIVER = "return_home"  # ... and while a return to base drives (ruling R7)


def driver_label(driver: str) -> str:
    """How an operator message names what ``MissionService.driver()`` answered."""
    if driver == AI_DRIVER:
        return "the AI drive loop"
    if driver == HOME_DRIVER:
        return "the return to base"
    return f"mission {driver}"


REVOKED_DETAIL = "Paused: the tractor's authorisation was revoked. Authorise it, then resume."


class MissionService:
    def __init__(self, navigation_service: NavigationService):
        self.nav_service = navigation_service
        self.missions: dict[str, Mission] = {}
        self.mission_statuses: dict[str, MissionStatus] = {}
        self.mission_tasks: dict[str, asyncio.Task] = {}
        self.listeners: list[MissionListener] = []  # this service's own, besides the global ones
        self._loop: asyncio.AbstractEventLoop | None = None  # captured by the first launch

    def add_listener(self, listener: MissionListener) -> None:
        if listener not in self.listeners:
            self.listeners.append(listener)

    def _notify(
        self,
        kind: str,
        mission_id: str,
        reason: MissionReason | None = None,
        detail: str | None = None,
    ) -> None:
        """Tell the listeners what just happened; never raises, never waits for them.

        Called after the state change is complete and outside any critical section. The
        stop paths call it synchronously, possibly from a non-loop thread (the E-stop
        latch is thread-safe), so the listeners run later on the event loop
        (``call_soon_threadsafe``) and a slow or failing one cannot hold up a stop.
        """
        try:
            listeners = [*_GLOBAL_LISTENERS, *self.listeners]
            if not listeners:
                return
            status = self.mission_statuses.get(mission_id)
            event = MissionEvent(
                kind,
                mission_id,
                datetime.datetime.now(datetime.UTC),
                reason,
                detail,
                None if status is None else status.current_waypoint_index,
            )
            loop = self._loop
            if loop is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(_dispatch, listeners, event)
                    return
                except RuntimeError:  # the loop closed between the check and the call
                    pass
            _dispatch(listeners, event)
        except Exception:
            logger.exception("Mission %s: %s notification failed", mission_id, kind)

    async def create_mission(self, name: str, waypoints: list[MissionWaypoint]) -> Mission:
        if not waypoints:
            raise ValueError("A mission needs at least one waypoint.")
        mission = Mission(
            name=name,
            waypoints=waypoints,
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        self.missions[mission.id] = mission
        self.mission_statuses[mission.id] = MissionStatus(mission_id=mission.id, status="idle")
        return mission

    def driver(self) -> str | None:
        """What commands the levers now: a mission id, ``AI_DRIVER``, or None.

        Only one thing may drive. A mission counts until its task has finished
        (the task's last act is the safe stop), whatever its status says.
        """
        for mission_id, task in self.mission_tasks.items():
            if not task.done():
                return mission_id
        if self.nav_service.ai_driving():
            return AI_DRIVER
        returning = getattr(self.nav_service, "returning_home", None)
        return HOME_DRIVER if returning is not None and returning() else None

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
        active = self.driver()
        if active == mission.id:
            # A paused loop exits a moment later; two tasks must never drive
            # the levers at once.
            detail = (
                "Mission is still stopping - try again in a moment."
                if self.mission_statuses[mission.id].status == "paused"
                else "Mission is already running."
            )
            return MissionRefused(MissionReason.INVALID_STATE, detail)
        if active is not None:
            what = driver_label(active)
            return MissionRefused(
                MissionReason.ANOTHER_MISSION_ACTIVE,
                f"Cannot {verb}: {what} is active - stop it first.",
            )
        unauthorized = self.nav_service.authorization_blocker()
        if unauthorized:
            return MissionRefused(MissionReason.NOT_AUTHORIZED, f"Cannot {verb}: {unauthorized}.")
        blocker = self.nav_service.run_blocker()  # the engine, the battery, the interlocks
        if blocker:
            return MissionRefused(blocker.reason, f"Cannot {verb}: {blocker.why}.")
        silent = self.nav_service.obstacle_sensor_blocker()  # an obstacle itself is no refusal
        if silent:
            return MissionRefused(
                MissionReason.OBSTACLE_SENSOR_UNAVAILABLE, f"Cannot {verb}: {silent}."
            )
        weather = self._weather_blocker()
        if weather:
            return MissionRefused(MissionReason.WEATHER, f"Cannot {verb}: {weather}.")
        missing = self.nav_service.fix_blocker()
        if missing:
            return MissionRefused(missing[0], f"Cannot {verb}: {missing[1]}.")
        blocker = self.nav_service.mission_path_blocker(mission, index)
        if blocker:
            return MissionRefused(MissionReason.GEOFENCE, f"Cannot {verb}: {blocker}.")
        # Last, so the operator attests once everything else is ready: it lapses in 60 s (R17).
        unattested = self.nav_service.attestation_blocker()
        if unattested:
            return MissionRefused(
                MissionReason.ATTESTATION_REQUIRED, f"Cannot {verb}: {unattested}."
            )
        return None

    def _take_attestation(self, mission_id: str) -> None:
        """The start takes the operator's attestation (R17); the run holds it until its task
        ends. Right after ``_launch``, with no ``await`` since ``_drive_refusal`` passed."""
        task = self.mission_tasks[mission_id]
        self.nav_service.claim_attestation(
            "mission", lambda: not task.done(), mission_id=mission_id, source="mission"
        )

    @staticmethod
    def _weather_blocker() -> str | None:
        """Rain or wind past the planning advice forbids a start; None otherwise.

        ``insufficient-data`` is not a refusal: the mower has no rain or wind source yet, and a
        missing forecast is not a reason to strand it.
        """
        from .weather_service import weather_service
        from .websocket_hub import websocket_hub

        try:
            manager = getattr(websocket_hub, "_sensor_manager", None)
            reading = getattr(getattr(manager, "environmental", None), "last_reading", None)
            current = {
                "temperature_c": getattr(reading, "temperature", None),
                "humidity_percent": getattr(reading, "humidity", None),
                # No source supplies these yet; the advice reads them when one does.
                "precipitation_mm": getattr(reading, "precipitation_mm", None),
                "wind_speed_ms": getattr(reading, "wind_speed_ms", None),
            }
            advice = weather_service.get_planning_advice(current)
        except Exception:
            logger.exception("weather planning advice failed")
            return None
        if advice.get("advice") != "no-mow":
            return None
        return "weather does not allow mowing now (" + ", ".join(advice.get("reasons") or []) + ")"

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
        self._launch(mission)
        self._take_attestation(mission.id)
        self._notify("started", mission.id)

    def _launch(self, mission: Mission, **resume: object) -> None:
        self._loop = asyncio.get_running_loop()
        task = asyncio.create_task(self._drive(mission, **resume))
        self.mission_tasks[mission.id] = task
        task.add_done_callback(self._mission_completed_callback(mission.id))

    async def _drive(self, mission: Mission, **resume: object) -> None:
        """The mission task. However it ends, it leaves the outputs safe.

        Completion, a pause, an abort, a cancel and an unexpected exception all
        pass through the ``finally``: levers neutral, PTO off, throttle idle.
        That stop finishes (with its E-stop escalation) even when the task is
        cancelled again while it runs: see ``NavigationService.safe_stop``.
        """
        try:
            await self.nav_service.execute_mission(mission, **resume)
        finally:
            await self.nav_service.safe_stop("mission")

    def _mission_completed_callback(self, mission_id: str):
        def callback(task: asyncio.Task, mid=mission_id):
            event: tuple[str, MissionReason | None, str | None] | None = None
            try:
                task.result()
                if self.mission_statuses[mid].status == "running":
                    self.mission_statuses[mid].status = "completed"
                    self.mission_statuses[mid].completion_percentage = 100
                    event = ("completed", None, None)
            except asyncio.CancelledError:
                # A stop cancels the task but parks the mission as "paused".
                if self.mission_statuses[mid].status == "running":
                    self.mission_statuses[mid].status = "aborted"
                    event = ("aborted", None, None)
            except Exception as e:
                status = self.mission_statuses[mid]
                status.status = "failed"
                status.failure_reason = (
                    MissionReason.ENGINE_NOT_RUNNING
                    if isinstance(e, EngineNotRunning)
                    else MissionReason.ERROR
                )
                status.reason_detail = str(e) or type(e).__name__
                logger.error("Mission %s failed: %s", mid, e, exc_info=e)
                event = ("failed", status.failure_reason, status.reason_detail)
            finally:
                # Only drop our own entry: a resume may already have replaced it.
                if self.mission_tasks.get(mid) is task:
                    del self.mission_tasks[mid]
            if event is not None:
                self._notify(event[0], mid, event[1], event[2])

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
        await self._settle(mission_id)

    def pause_for(self, mission_id: str, reason: MissionReason, detail: str) -> None:
        """Park a running mission for ``reason``; called by its own drive loop."""
        status = self.mission_statuses.get(mission_id)
        if status is not None and status.status == "running":
            self._pause(status, reason, detail, cancel=False)  # the loop returns by itself

    def pause_unauthorized(self, mission_id: str) -> None:
        """Park a running mission whose tractor lost its authorisation (drive loop)."""
        self.pause_for(mission_id, MissionReason.NOT_AUTHORIZED, REVOKED_DETAIL)

    def _pause(
        self, status: MissionStatus, reason: MissionReason, detail: str, cancel: bool = True
    ) -> None:
        """Mark paused and disarm the drive task. Synchronous: nothing drives after it."""
        status.status = "paused"
        status.pause_reason = reason
        status.reason_detail = detail
        self._save_waypoint(status)
        task = self.mission_tasks.get(status.mission_id)
        if task is not None and not task.done():
            self.nav_service.navigation_state.navigation_mode = NavigationMode.PAUSED
            if cancel:
                task.cancel()
        self._notify("paused", status.mission_id, reason, detail)

    async def _settle(self, mission_id: str) -> None:
        """Wait for the mission's task to finish its safe stop; without one, stop here."""
        task = self.mission_tasks.get(mission_id)
        if task is not None:
            await asyncio.wait({task})
        elif self.driver() is None:
            await self.nav_service.safe_stop("mission")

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
        self._launch(mission, start_index=resume_index, blade_off_until_start=True)
        self._take_attestation(mission_id)
        self._notify("resumed", mission_id)

    def _save_waypoint(self, status: MissionStatus) -> None:
        """Remember where the mission stopped, so a resume continues from there."""
        # Past the final waypoint the index equals the waypoint count; a resume
        # then continues at the final one (it is there already) and completes.
        index = self.nav_service.navigation_state.current_waypoint_index
        mission = self.missions.get(status.mission_id)  # must never raise: E-stop path
        if mission is not None and mission.waypoints:
            index = min(index, len(mission.waypoints) - 1)
        status.current_waypoint_index = index

    def _halt(self, reason: MissionReason, detail: str) -> None:
        """Park every running mission and cancel its task. Synchronous."""
        for status in self.mission_statuses.values():
            if status.status == "running":
                self._pause(status, reason, detail)

    def halt_for_estop(self) -> None:
        """Park every running mission; called synchronously from the E-stop latch.

        The mission becomes ``paused`` and its task is cancelled, so nothing
        commands the levers again when the latch is cleared. Only an explicit
        ``resume_mission`` / ``start_mission`` (refused while latched) restarts it.
        """
        why = latch_reason() or "unknown"
        reason = MissionReason.GEOFENCE if why.startswith("geofence") else MissionReason.ESTOP
        self._halt(reason, f"Emergency stop ({why}).")
        if any(s.status == "paused" for s in self.mission_statuses.values()):
            self.nav_service.navigation_state.navigation_mode = NavigationMode.PAUSED

    def halt_unauthorized(self, why: str = "revoked") -> None:
        """Park every running mission; called synchronously when authorisation is lost.

        Not polled: a revoke followed at once by an authorise still pauses.
        """
        detail = REVOKED_DETAIL if why == "revoked" else f"Paused: authorisation lost ({why})."
        self._halt(MissionReason.NOT_AUTHORIZED, detail)

    async def abort_mission(self, mission_id: str):
        status = self._status_or_404(mission_id)
        was_active = status.status in ("running", "paused")
        status.status = "aborted"
        status.pause_reason = None
        status.reason_detail = "Aborted by the operator."
        task = self.mission_tasks.get(mission_id)
        if task is not None and not task.done():
            task.cancel()
        if was_active:
            self._notify("aborted", mission_id, MissionReason.OPERATOR, status.reason_detail)
        await self._settle(mission_id)
        if self.driver() is None:  # never stop a different mission that is driving
            await self.nav_service.stop_navigation()

    async def get_mission_status(self, mission_id: str) -> MissionStatus:
        status = self._status_or_404(mission_id)
        status.obstacle_hold = None

        if status.status == "running":
            hold = self.nav_service.obstacle_hold_report()
            if hold is not None and hold.run == "mission":
                status.obstacle_hold = hold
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


def _with_hold(payload: dict[str, object], hold: ObstacleHold | None) -> dict[str, object]:
    """A mission's hold is shown only beside that mission running; another run's, always."""
    shown = hold is not None and (hold.run != "mission" or payload["status"] == "running")
    payload["obstacle_hold"] = hold.model_dump(mode="json") if shown else None
    return payload


async def build_jobs_progress_payload(
    service: "MissionService | None",
    hold: ObstacleHold | None = None,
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

    ``hold`` is the obstacle stop's hold on the run that drives now, of any kind
    (``NavigationService.obstacle_hold_report``); it goes out as ``obstacle_hold``.
    """
    idle: dict[str, object] = {
        "current_job": "",
        "progress_percent": 0.0,
        "remaining_time_min": 0,
        "status": "idle",
        "source": "idle",
    }
    if service is None:
        return _with_hold(idle, hold)

    # Prefer a running mission; fall back to a paused one.
    active_id: str | None = None
    for mission_id, mission_status in service.mission_statuses.items():
        if mission_status.status == "running":
            active_id = mission_id
            break
        if mission_status.status == "paused" and active_id is None:
            active_id = mission_id
    if active_id is None:
        return _with_hold(idle, hold)

    status = await service.get_mission_status(active_id)
    mission = service.missions.get(active_id)
    ui_status = (
        "running"
        if status.status == "running"
        else "paused"
        if status.status == "paused"
        else "idle"
    )
    payload: dict[str, object] = {
        "current_job": mission.name if mission is not None else active_id,
        "progress_percent": round(float(status.completion_percentage or 0.0), 1),
        "remaining_time_min": 0,
        "status": ui_status,
        "source": "mission",
    }
    return _with_hold(payload, hold)
