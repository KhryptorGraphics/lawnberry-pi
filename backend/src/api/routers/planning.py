"""Mission planning job endpoints (v2).

CRUD for operator-defined scheduled mowing jobs (name, schedule, zones,
priority, enabled). Jobs are persisted to the data directory so the schedule
survives a restart. A job may instead carry explicit ``waypoints`` (a taught
path, written by ``services/teach_store.py``): its start drives that path.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, Response

from ...core.off_loop import store
from ..deps import require_operator_auth

router = APIRouter()

_JOBS_FILE = "planning_jobs_v2.json"


def _data_dir() -> Path:
    path = Path(os.getenv("LAWNBERRY_DATA_DIR", "./data"))
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return path


def load_jobs() -> dict[str, dict[str, Any]]:
    """The saved planning jobs by id; ``{}`` when there are none or the file is unreadable."""
    path = _data_dir() / _JOBS_FILE
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_jobs(jobs: dict[str, dict[str, Any]]) -> None:
    """Write the planning jobs. Raises ``OSError`` when the file cannot be written."""
    (_data_dir() / _JOBS_FILE).write_text(json.dumps(jobs, indent=2, default=str))


_load_jobs = load_jobs  # the name schedules.py imports


def _save_jobs(jobs: dict[str, dict[str, Any]]) -> None:
    """The routes' own save: as before, a failed write is not reported to the client."""
    try:
        save_jobs(jobs)
    except Exception:
        pass


@router.get("/planning/jobs")
@store.route
def list_planning_jobs() -> list[dict[str, Any]]:
    return list(_load_jobs().values())


@router.post("/planning/jobs", dependencies=[Depends(require_operator_auth)])
@store.route
def create_planning_job(payload: dict) -> JSONResponse:
    job_id = str(uuid.uuid4())
    job = {
        "id": job_id,
        "name": payload.get("name", ""),
        "schedule": payload.get("schedule"),
        "zones": payload.get("zones", []),
        "priority": payload.get("priority", 1),
        "enabled": payload.get("enabled", True),
        "created_at": datetime.now(UTC).isoformat(),
    }
    jobs = _load_jobs()
    jobs[job_id] = job
    _save_jobs(jobs)
    return JSONResponse(status_code=201, content=job)


@router.delete("/planning/jobs/{job_id}", dependencies=[Depends(require_operator_auth)])
@store.route
def delete_planning_job(job_id: str) -> Response:
    jobs = _load_jobs()
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Planning job not found")
    del jobs[job_id]
    _save_jobs(jobs)
    return Response(status_code=204)


# Job lifecycle: a planning job is an autonomous mowing run over its zones.
# action -> (autonomy result status that means it happened, job status to record)
_JOB_ACTIONS = {
    "start": ("started", "running"),
    "pause": ("paused", "paused"),
    "resume": ("running", "running"),
    "cancel": ("stopped", "cancelled"),
}


@router.post("/planning/jobs/{job_id}/{action}", dependencies=[Depends(require_operator_auth)])
async def planning_job_action(job_id: str, action: str) -> JSONResponse:
    if action not in _JOB_ACTIONS:
        raise HTTPException(status_code=422, detail=f"Unknown action: {action}")
    jobs = await store.run(_load_jobs)
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Planning job not found")

    from ...services.autonomy_service import get_autonomy_service

    autonomy = get_autonomy_service()
    job = jobs[job_id]

    if action == "start":
        # A path job (a ``waypoints`` key, or a taught path that lost it) is driven as
        # that path, through the same gated mission start. It is never mowed as zones:
        # with its waypoints missing, empty or malformed the start is refused.
        is_path = "waypoints" in job or job.get("kind") == "taught_path"
        result = await autonomy.start(
            job.get("zones") or None,
            waypoints=(job.get("waypoints") or []) if is_path else None,
            name=job.get("name"),
        )
        job["mission_id"] = result.get("mission_id")
    elif action == "pause":
        result = await autonomy.pause()
    elif action == "resume":
        result = await autonomy.resume()
    else:  # cancel
        result = await autonomy.stop()

    # Record what happened, not what was asked: a refused action leaves the
    # job's status as it was.
    happened, recorded = _JOB_ACTIONS[action]
    accepted = result.get("status") == happened
    job["status"] = recorded if accepted else job.get("status", "idle")
    job["last_action"] = {
        "action": action,
        "accepted": accepted,
        "result": result.get("status"),
        "reason": result.get("reason"),
        "detail": result.get("detail"),
        "at": datetime.now(UTC).isoformat(),
    }

    jobs[job_id] = job
    await store.run(_save_jobs, jobs)
    return JSONResponse(status_code=200, content={"job": job, "autonomy": result})
