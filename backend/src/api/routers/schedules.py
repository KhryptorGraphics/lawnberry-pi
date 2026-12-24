"""Mowing schedules and their due reminders (v2).

Schedules remind; they never start the mower. A due reminder is acknowledged,
skipped, or marked started after the operator started the job through
``POST /api/v2/planning/jobs/{id}/start``; ``.../started`` only records that.
Validation errors answer 422 ``{"detail": sentence, "errors": [{field, message}]}``;
a data file that cannot be read or saved answers 500 with a sentence.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ValidationError

from ...core.off_loop import store
from ...models.schedule import (
    DAYS,
    DUE_WINDOW_DEFAULT,
    DUE_WINDOW_MAX,
    DUE_WINDOW_MIN,
    OPEN_STATUSES,
    EnabledBody,
    Schedule,
    ScheduleFields,
    ScheduleSettings,
    StartedBody,
    zone_or_none,
)
from ...scheduler.schedule_rules import next_occurrence
from ...scheduler.schedule_runner import (
    StoreError,
    due_window_minutes,
    expire_open,
    iso,
    load_due,
    load_schedules,
    load_state,
    save_due,
    save_schedules,
    save_state,
    skip_capabilities,
    uses_skip_rules,
    valid_schedules,
    weather_snapshot,
)
from ..deps import require_operator_auth
from .planning import _load_jobs as load_planning_jobs


class StoreErrorRoute(APIRoute):
    """Answer a StoreError as HTTP 500 with its sentence instead of a bare 500."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            try:
                return await handler(request)
            except StoreError as exc:
                return JSONResponse(status_code=500, content={"detail": str(exc)})

        return guarded


router = APIRouter(route_class=StoreErrorRoute)
_auth = [Depends(require_operator_auth)]

STATEMENT = "Schedules remind; they never start the mower."
POLL_INTERVAL_S = 15
DUE_HISTORY_SHOWN = 50


# ------------------------------------------------------------------ helpers


def default_timezone() -> str:
    """The OS timezone (/etc/timezone or /etc/localtime), else UTC.

    ``detect_system_timezone``'s default GPS lookup builds a SensorManager with
    2.5 s timeouts in a fresh event loop; a request must not wait on that, so
    the lookup is replaced by one that answers None. ``cache=False`` keeps this
    OS-only answer out of the cache the maintenance route shares.
    """
    try:
        from ...services.timezone_service import detect_system_timezone

        name = detect_system_timezone(gps_lookup=lambda: None, cache=False).timezone
    except Exception:
        name = "UTC"
    return name if zone_or_none(name) else "UTC"


def invalid(errors: list[dict[str, str]]) -> JSONResponse:
    if len(errors) == 1:
        detail = errors[0]["message"]
    else:
        detail = f"{len(errors)} fields need attention: {', '.join(e['field'] for e in errors)}."
    return JSONResponse(status_code=422, content={"detail": detail, "errors": errors})


_PLAIN = {
    "missing": "This field is required.",
    "extra_forbidden": "This field is not accepted here.",
}


def field_errors(exc: ValidationError) -> list[dict[str, str]]:
    """One {field, message} per pydantic error; every message is a sentence."""
    errors = []
    for err in exc.errors():
        message = _PLAIN.get(err["type"]) or err["msg"].removeprefix("Value error, ")
        errors.append(
            {
                "field": ".".join(str(part) for part in err["loc"]) or "body",
                "message": message if message.endswith(".") else f"{message}.",
            }
        )
    return errors


async def parse_body(request: Request, model: type[BaseModel]) -> BaseModel | JSONResponse:
    """The body validated as ``model``, or the 422 response to send."""
    try:
        payload = await request.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return invalid([{"field": "body", "message": "The request body must be a JSON object."}])
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        return invalid(field_errors(exc))


async def context_errors(fields: ScheduleFields) -> list[dict[str, str]]:
    """Checks that need other stores: the planning job and the weather capabilities."""
    errors = []
    job_id = fields.job.planning_job_id
    if job_id and job_id not in await store.run(load_planning_jobs):
        errors.append(
            {"field": "job.planning_job_id", "message": f"No planning job has the id {job_id!r}."}
        )
    if uses_skip_rules(fields):
        caps = skip_capabilities(await weather_snapshot())
        used = {"raining": fields.skip_if.raining, "wind_above_ms": fields.skip_if.wind_above_ms}
        for option, value in used.items():
            if value not in (False, None) and not caps[option]["available"]:
                errors.append({"field": f"skip_if.{option}", "message": caps[option]["reason"]})
    return errors


async def validated_fields(request: Request) -> ScheduleFields | JSONResponse:
    fields = await parse_body(request, ScheduleFields)
    if isinstance(fields, JSONResponse):
        return fields
    errors = await context_errors(fields)
    return invalid(errors) if errors else fields


def view(schedule: Schedule, now: datetime) -> dict[str, Any]:
    data = schedule.model_dump()
    fire = next_occurrence(schedule, now)
    data["next_run"] = (
        None
        if fire is None
        else {
            "utc": iso(fire),
            "local": iso(fire.astimezone(ZoneInfo(schedule.timezone))),
            "timezone": schedule.timezone,
        }
    )
    return data


def not_found(what: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": f"{what} not found."})


def conflict(detail: str) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": detail})


def stored(schedules: dict[str, dict[str, Any]], schedule_id: str) -> Schedule | None:
    data = schedules.get(schedule_id)
    return Schedule.model_validate(data) if data is not None else None


# ------------------------------------------------------------------ schedules
# Fixed paths (/options, /settings, /due...) come before /schedules/{schedule_id}.


@router.get("/schedules")
@store.route
def list_schedules() -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "schedules": [view(s, now) for s in valid_schedules(load_schedules())],
        "server_time_utc": iso(now),
        "default_timezone": default_timezone(),
        "statement": STATEMENT,
    }


@router.post("/schedules", status_code=201, dependencies=_auth)
async def create_schedule(request: Request) -> Response:
    fields = await validated_fields(request)
    if isinstance(fields, JSONResponse):
        return fields
    return await store.run(_create, fields)


def _create(fields: ScheduleFields) -> Response:
    now = datetime.now(UTC)
    schedule = Schedule(
        **fields.model_dump(exclude={"timezone"}),
        id=str(uuid4()),
        timezone=fields.timezone or default_timezone(),
        created_at=iso(now),
        updated_at=iso(now),
    )
    schedules = load_schedules()
    schedules[schedule.id] = schedule.model_dump()
    save_schedules(schedules)
    return JSONResponse(status_code=201, content=view(schedule, now))


@router.get("/schedules/options")
async def schedule_options() -> dict[str, Any]:
    return await store.run(_options, await weather_snapshot())


def _options(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "days": list(DAYS),
        "skip_if": skip_capabilities(snapshot),
        "due_window_minutes": {
            "value": due_window_minutes(load_state()),
            "min": DUE_WINDOW_MIN,
            "max": DUE_WINDOW_MAX,
            "default": DUE_WINDOW_DEFAULT,
        },
        "default_timezone": default_timezone(),
    }


@router.put("/schedules/settings", dependencies=_auth)
async def put_schedule_settings(request: Request) -> Response:
    settings = await parse_body(request, ScheduleSettings)
    if isinstance(settings, JSONResponse):
        return settings
    return await store.run(_save_settings, settings)


def _save_settings(settings: ScheduleSettings) -> Response:
    state = load_state()
    state["due_window_minutes"] = settings.due_window_minutes
    save_state(state)
    return JSONResponse(content={"due_window_minutes": settings.due_window_minutes})


# ------------------------------------------------------------------ due reminders


@router.get("/schedules/due")
@store.route
def list_due() -> dict[str, Any]:
    items = load_due()
    expire_open(items, datetime.now(UTC))  # shown as expired now; the tick persists it
    newest_first = sorted(items, key=lambda i: i.get("due_at_utc", ""), reverse=True)
    return {
        "due": [i for i in newest_first if i.get("status") in OPEN_STATUSES],
        "history": newest_first[:DUE_HISTORY_SHOWN],
        "poll_interval_s": POLL_INTERVAL_S,
    }


def transition(
    item_id: str,
    to: str,
    allowed: frozenset[str],
    note: str | None,
    check: Any = None,
    started: dict[str, Any] | None = None,
) -> Response:
    """Move a reminder to ``to``; 404 unknown, 409 when its status does not allow it."""
    now = datetime.now(UTC)
    items = load_due()
    expired = expire_open(items, now)  # past its window it is expired, whatever the tick did
    item = next((i for i in items if i.get("id") == item_id), None)
    if item is None:
        return not_found("Reminder")
    refusal = None
    if item.get("status") not in allowed:
        refusal = f"The reminder is {item.get('status')}, so it cannot be marked {to}."
    elif check is not None:
        refusal = check(item)
    if refusal is None:
        item.update(status=to, status_at_utc=iso(now), note=note)
        if started is not None:
            item["started"] = started
    if refusal is None or expired:
        save_due(items)
    return conflict(refusal) if refusal else JSONResponse(content=item)


@router.post("/schedules/due/{item_id}/acknowledge", dependencies=_auth)
@store.route
def acknowledge_due(item_id: str) -> Response:
    return transition(item_id, "acknowledged", frozenset({"due"}), None)


@router.post("/schedules/due/{item_id}/skip", dependencies=_auth)
@store.route
def skip_due(item_id: str) -> Response:
    return transition(item_id, "skipped", OPEN_STATUSES, "Skipped by the operator.")


@router.post("/schedules/due/{item_id}/started", dependencies=_auth)
async def started_due(item_id: str, request: Request) -> Response:
    """Record that the operator started the job. This route starts nothing."""
    body = await parse_body(request, StartedBody)
    if isinstance(body, JSONResponse):
        return body
    return await store.run(_started, item_id, body)


def _started(item_id: str, body: StartedBody) -> Response:
    job = load_planning_jobs().get(body.planning_job_id)

    def check(item: dict[str, Any]) -> str | None:
        wanted = (item.get("job") or {}).get("planning_job_id")
        if wanted and wanted != body.planning_job_id:
            return f"This reminder is for planning job {wanted}, not {body.planning_job_id}."
        if job is None:
            return f"No planning job has the id {body.planning_job_id}."
        last = job.get("last_action") or {}
        if last.get("action") != "start" or last.get("accepted") is not True:
            return (
                "That planning job has no accepted start; start it from the dashboard first, "
                "then mark the reminder started."
            )
        return None

    mission_id = body.mission_id or (job or {}).get("mission_id")
    return transition(
        item_id,
        "started",
        OPEN_STATUSES,
        f"Started by the operator as planning job {body.planning_job_id}.",
        check=check,
        started={"planning_job_id": body.planning_job_id, "mission_id": mission_id},
    )


# ------------------------------------------------------------------ one schedule


@router.get("/schedules/{schedule_id}")
@store.route
def get_schedule(schedule_id: str) -> Response:
    schedule = stored(load_schedules(), schedule_id)
    if schedule is None:
        return not_found("Schedule")
    return JSONResponse(content=view(schedule, datetime.now(UTC)))


@router.put("/schedules/{schedule_id}", dependencies=_auth)
async def replace_schedule(schedule_id: str, request: Request) -> Response:
    if schedule_id not in await store.run(load_schedules):
        return not_found("Schedule")
    fields = await validated_fields(request)
    if isinstance(fields, JSONResponse):
        return fields
    return await store.run(_replace, schedule_id, fields)


def _replace(schedule_id: str, fields: ScheduleFields) -> Response:
    now = datetime.now(UTC)
    schedules = load_schedules()  # reloaded after the awaits above
    current = stored(schedules, schedule_id)
    if current is None:
        return not_found("Schedule")
    schedule = Schedule(
        **fields.model_dump(exclude={"timezone"}),
        id=schedule_id,
        timezone=fields.timezone or default_timezone(),
        created_at=current.created_at,
        updated_at=iso(now),
    )
    schedules[schedule_id] = schedule.model_dump()
    save_schedules(schedules)
    return JSONResponse(content=view(schedule, now))


@router.patch("/schedules/{schedule_id}", dependencies=_auth)
async def set_schedule_enabled(schedule_id: str, request: Request) -> Response:
    body = await parse_body(request, EnabledBody)
    if isinstance(body, JSONResponse):
        return body
    return await store.run(_enable, schedule_id, body)


def _enable(schedule_id: str, body: EnabledBody) -> Response:
    now = datetime.now(UTC)
    schedules = load_schedules()
    current = stored(schedules, schedule_id)
    if current is None:
        return not_found("Schedule")
    schedule = current.model_copy(update={"enabled": body.enabled, "updated_at": iso(now)})
    schedules[schedule_id] = schedule.model_dump()
    save_schedules(schedules)
    return JSONResponse(content=view(schedule, now))


@router.delete("/schedules/{schedule_id}", dependencies=_auth)
@store.route
def delete_schedule(schedule_id: str) -> Response:
    schedules = load_schedules()
    if schedule_id not in schedules:
        return not_found("Schedule")
    del schedules[schedule_id]
    save_schedules(schedules)
    return Response(status_code=204)
