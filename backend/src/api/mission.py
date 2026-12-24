"""Mission API: create, start, pause, resume, abort, list and report status of missions under
/api/v2/missions.
"""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from ..models.mission import Mission, MissionCreationRequest, MissionStatus
from ..services.mission_service import (
    MissionNotFound,
    MissionRefused,
    MissionService,
    get_mission_service,
)
from .deps import require_operator_auth

router = APIRouter()


def _refused(exc: MissionRefused) -> JSONResponse:
    """409: the mission exists but the action is refused now. ``reason`` is a MissionReason."""
    return JSONResponse(status_code=409, content={"detail": str(exc), "reason": exc.reason.value})


@router.post(
    "/api/v2/missions/create",
    response_model=Mission,
    dependencies=[Depends(require_operator_auth)],
)
async def create_mission(
    request: MissionCreationRequest,
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """Create a new mission."""
    try:
        mission = await mission_service.create_mission(request.name, request.waypoints)
        return mission
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/api/v2/missions/{mission_id}/start", dependencies=[Depends(require_operator_auth)])
async def start_mission(
    mission_id: str,
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """Start a mission."""
    try:
        await mission_service.start_mission(mission_id)
        return {"status": "Mission started"}
    except MissionNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except MissionRefused as e:
        return _refused(e)


@router.post("/api/v2/missions/{mission_id}/pause")
async def pause_mission(
    mission_id: str,
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """Pause a mission."""
    try:
        await mission_service.pause_mission(mission_id)
        return {"status": "Mission paused"}
    except MissionNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except MissionRefused as e:
        return _refused(e)


@router.post("/api/v2/missions/{mission_id}/resume", dependencies=[Depends(require_operator_auth)])
async def resume_mission(
    mission_id: str,
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """Resume a paused mission."""
    try:
        await mission_service.resume_mission(mission_id)
        return {"status": "Mission resumed"}
    except MissionNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except MissionRefused as e:
        return _refused(e)


@router.post("/api/v2/missions/{mission_id}/abort")
async def abort_mission(
    mission_id: str,
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """Abort a mission."""
    try:
        await mission_service.abort_mission(mission_id)
        return {"status": "Mission aborted"}
    except MissionNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except MissionRefused as e:
        return _refused(e)


@router.get("/api/v2/missions/{mission_id}/status", response_model=MissionStatus)
async def get_mission_status(
    mission_id: str,
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """Get the status of a mission."""
    try:
        status = await mission_service.get_mission_status(mission_id)
        return status
    except MissionNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except MissionRefused as e:
        return _refused(e)


@router.get("/api/v2/missions/list", response_model=list[Mission])
async def list_missions(
    mission_service: MissionService = Depends(get_mission_service),  # noqa: B008
):
    """List all saved missions."""
    return await mission_service.list_missions()
