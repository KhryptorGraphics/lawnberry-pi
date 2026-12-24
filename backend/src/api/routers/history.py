"""Job history (v2): finished mission runs, newest first. Read only."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ...core.off_loop import store
from ...scheduler.history_recorder import get_history_recorder, load_history
from .schedules import StoreErrorRoute, field_errors, invalid, not_found

router = APIRouter(route_class=StoreErrorRoute)


class HistoryQuery(BaseModel):
    model_config = ConfigDict(extra="ignore")

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    outcome: Literal["completed", "aborted", "failed", "unknown"] | None = None


@router.get("/history/jobs")
async def list_job_history(request: Request) -> Response:
    try:
        query = HistoryQuery.model_validate(dict(request.query_params))
    except ValidationError as exc:
        return invalid(field_errors(exc))
    items = (await store.run(load_history))[::-1]
    if query.outcome:
        items = [i for i in items if i.get("outcome") == query.outcome]
    recorder = get_history_recorder()
    body: dict[str, Any] = {
        "items": items[query.offset : query.offset + query.limit],
        "total": len(items),
        "limit": query.limit,
        "offset": query.offset,
        "recorder": {
            "running": recorder.running,
            "method": "polling",
            "interval_s": recorder.interval_s,
        },
    }
    return JSONResponse(content=body)


@router.get("/history/jobs/{record_id}")
@store.route
def get_job_history(record_id: str) -> Response:
    record = next((r for r in load_history() if r.get("id") == record_id), None)
    return JSONResponse(content=record) if record else not_found("History record")
