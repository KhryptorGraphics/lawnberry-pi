"""Teach-and-repeat endpoints (v2), mounted under ``/api/v2/teach``.

The operator drives the mower by hand; these routes record the RTK track and
save it as a boundary, an exclusion zone or a path. Recording only listens and
saving only writes data: no route here moves the mower or starts anything.
Contract: ``plan/2026-11-22-alignment/08-teach-and-repeat.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from ...models.teach import TeachReviewRequest, TeachSaveRequest, TeachStartRequest
from ...services.teach_service import (
    TeachConflict,
    TeachNotFound,
    TeachUnsavable,
    get_teach_service,
)
from ..deps import require_operator_auth

logger = logging.getLogger(__name__)

router = APIRouter()
_auth = [Depends(require_operator_auth)]


async def _call(action: Callable[[], Awaitable[Any]]) -> Any:
    """Run a service call, mapping its refusals to 404 / 409 / 422 / 500."""
    try:
        return await action()
    except TeachNotFound as exc:
        raise HTTPException(status_code=404, detail="Recording not found") from exc
    except TeachConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TeachUnsavable as exc:
        raise HTTPException(
            status_code=422, detail={"message": exc.message, "problems": exc.problems}
        ) from exc
    except OSError as exc:
        logger.error("Teach: storage failure: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"The recording could not be written to disk: {exc}"
        ) from exc


@router.post("/teach/start", dependencies=_auth)
async def teach_start(body: TeachStartRequest) -> dict[str, Any]:
    """Begin recording a boundary, an exclusion zone or a path."""
    return await _call(
        lambda: get_teach_service().start_recording(
            body.kind, body.name, body.allow_float, body.min_spacing_m, body.max_accuracy_m
        )
    )


@router.post("/teach/pause", dependencies=_auth)
async def teach_pause() -> dict[str, Any]:
    """Stop storing points; the track is kept."""
    return await _call(get_teach_service().pause)


@router.post("/teach/resume", dependencies=_auth)
async def teach_resume() -> dict[str, Any]:
    """Continue the same track."""
    return await _call(get_teach_service().resume)


@router.post("/teach/stop", dependencies=_auth)
async def teach_stop() -> dict[str, Any]:
    """End the track and keep it for review."""
    return await _call(get_teach_service().stop)


@router.post("/teach/discard", dependencies=_auth)
async def teach_discard() -> dict[str, Any]:
    """Delete the active recording."""
    return await _call(get_teach_service().discard)


@router.get("/teach/status")
async def teach_status(since: int = Query(default=0, ge=0)) -> dict[str, Any]:
    """State, counters, the live fix, and the stored points from index ``since``."""
    return await _call(lambda: get_teach_service().status(since))


@router.get("/teach/recordings")
async def teach_recordings() -> dict[str, Any]:
    """Every recording on disk."""
    return {"recordings": await _call(get_teach_service().list_recordings)}


@router.get("/teach/recordings/{recording_id}")
async def teach_recording(recording_id: str) -> dict[str, Any]:
    """One recording with its whole track."""
    return await _call(lambda: get_teach_service().get_recording(recording_id))


@router.post("/teach/recordings/{recording_id}/review", dependencies=_auth)
async def teach_review(recording_id: str, body: TeachReviewRequest | None = None) -> dict[str, Any]:
    """Simplified geometry, measurements and problems of a recording. Changes nothing."""
    body = body or TeachReviewRequest()
    return await _call(
        lambda: get_teach_service().review(recording_id, body.simplify_tolerance_m, body.close)
    )


@router.post("/teach/recordings/{recording_id}/save", dependencies=_auth)
async def teach_save(recording_id: str, body: TeachSaveRequest | None = None) -> dict[str, Any]:
    """Save a stopped recording as a map zone or a path job. Starts nothing."""
    body = body or TeachSaveRequest()
    return await _call(
        lambda: get_teach_service().save(
            recording_id, body.simplify_tolerance_m, body.close, body.name
        )
    )


@router.delete("/teach/recordings/{recording_id}", dependencies=_auth)
async def teach_delete(recording_id: str) -> dict[str, str]:
    """Remove a recording's files (not the zone or job it was saved as)."""
    return {"deleted": await _call(lambda: get_teach_service().delete(recording_id))}
