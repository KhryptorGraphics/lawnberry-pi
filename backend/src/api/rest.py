"""Core REST router mounted at /api/v2: map zones and locations, emergency stop, documentation
listing and bundles, and verification artifacts.
"""

import asyncio
from fastapi import APIRouter, Depends, HTTPException, Request, status, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from .deps import require_operator_auth
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any
import json
import hashlib
import logging
import re
import time
import os
import uuid
from email.utils import format_datetime, parsedate_to_datetime

from ..core.off_loop import bulk
from ..core.persistence import persistence
from ..safety.estop_handler import latch_estop, stop_failure_detail, trigger_emergency_stop
from .routers import telemetry
from .routers.auth import _resolve_manual_session

logger = logging.getLogger(__name__)
router = APIRouter()
legacy_router = APIRouter()

# Legacy WebSocket path
legacy_router.add_websocket_route("/ws/telemetry", telemetry.ws_telemetry)

# ----------------------- Map Zones -----------------------


class Point(BaseModel):
    latitude: float
    longitude: float


class Zone(BaseModel):
    id: str
    name: Optional[str] = None
    polygon: list[Point]
    priority: int = 0
    exclusion_zone: bool = False


_zones_store: list[Zone] = []
_zones_last_modified: datetime = datetime.now(timezone.utc)


@router.get("/map/zones", response_model=list[Zone])
def get_map_zones(request: Request):
    data = [z.model_dump(mode="json") for z in _zones_store]
    body = json.dumps(data, sort_keys=True).encode()
    etag = hashlib.sha256(body).hexdigest()
    inm = request.headers.get("if-none-match")
    ims = request.headers.get("if-modified-since")
    if inm == etag:
        return JSONResponse(status_code=304, content=None)
    if ims:
        try:
            ims_dt = parsedate_to_datetime(ims)
            if ims_dt.tzinfo is None:
                ims_dt = ims_dt.replace(tzinfo=timezone.utc)
            if ims_dt >= _zones_last_modified.replace(microsecond=0):
                return JSONResponse(status_code=304, content=None)
        except Exception:
            pass
    headers = {
        "ETag": etag,
        "Last-Modified": format_datetime(_zones_last_modified),
        "Cache-Control": "public, max-age=30",
    }
    return JSONResponse(content=data, headers=headers)


@router.post("/map/zones", response_model=list[Zone], dependencies=[Depends(require_operator_auth)])
def post_map_zones(zones: list[Zone]):
    global _zones_store
    _zones_store = zones
    global _zones_last_modified
    _zones_last_modified = datetime.now(timezone.utc)
    return _zones_store


# --------------------- Map Locations ---------------------


class Position(BaseModel):
    latitude: float | None = None
    longitude: float | None = None
    altitude: float | None = None
    accuracy: float | None = None
    gps_mode: str | None = None


class MapLocations(BaseModel):
    home: Optional[Position] = None


_locations_store = MapLocations()
_locations_last_modified: datetime = datetime.now(timezone.utc)


@router.get("/map/locations", response_model=MapLocations)
def get_map_locations(request: Request):
    data = _locations_store.model_dump(mode="json")
    body = json.dumps(data, sort_keys=True).encode()
    etag = hashlib.sha256(body).hexdigest()
    inm = request.headers.get("if-none-match")
    ims = request.headers.get("if-modified-since")
    if inm == etag:
        return JSONResponse(status_code=304, content=None)
    if ims:
        try:
            ims_dt = parsedate_to_datetime(ims)
            if ims_dt.tzinfo is None:
                ims_dt = ims_dt.replace(tzinfo=timezone.utc)
            if ims_dt >= _locations_last_modified.replace(microsecond=0):
                return JSONResponse(status_code=304, content=None)
        except Exception:
            pass
    headers = {
        "ETag": etag,
        "Last-Modified": format_datetime(_locations_last_modified),
        "Cache-Control": "public, max-age=30",
    }
    return JSONResponse(content=data, headers=headers)


@router.put(
    "/map/locations", response_model=MapLocations, dependencies=[Depends(require_operator_auth)]
)
def put_map_locations(locations: MapLocations):
    global _locations_store
    _locations_store = locations
    global _locations_last_modified
    _locations_last_modified = datetime.now(timezone.utc)
    return _locations_store


# ------------------------ Control V2 Endpoints ------------------------


class ControlResponseV2(BaseModel):
    accepted: bool
    audit_id: str
    result: str
    status_reason: Optional[str] = None
    watchdog_echo: Optional[str] = None
    watchdog_latency_ms: Optional[float] = None
    safety_checks: list[str] = []
    active_interlocks: list[str] = []
    remediation: Optional[dict[str, str]] = None
    telemetry_snapshot: Optional[dict[str, Any]] = None
    timestamp: str


def _raise_if_stop_unconfirmed(result: dict[str, Any]) -> None:
    """500 with the failed actuators when the latch is set but a write was not confirmed."""
    detail = stop_failure_detail(result)
    if detail:
        raise HTTPException(status_code=500, detail=detail)


# Never read more than this of an E-stop request body (the stop does not need it).
ESTOP_BODY_CAP_BYTES = 64 * 1024
ESTOP_BODY_READ_TIMEOUT_S = 1.0
# Strong references: a stop task must outlive a request that gave up (asyncio keeps weak ones).
_estop_tasks: set[asyncio.Task] = set()


def _start_estop(reason: str) -> asyncio.Task:
    """Latch now (synchronous), then run the hardware stop in a task of its own.

    Callers await it shielded: a request that is cancelled (a client that gave up) cannot
    cancel a stop that has begun.
    """
    latch_estop(reason)
    task = asyncio.ensure_future(trigger_emergency_stop(reason))
    _estop_tasks.add(task)
    task.add_done_callback(_estop_tasks.discard)
    return task


async def _read_estop_body(request: Request | None) -> dict[str, Any]:
    """Best-effort JSON-object body of an E-stop request; never raises, never blocks long.

    Anything that is not a JSON object (form, text, list, string, invalid JSON, binary,
    oversized, slow) degrades to ``{}``: the stop never depends on the body.
    """
    if request is None:
        return {}
    try:
        declared = request.headers.get("content-length")
        if declared is not None and int(declared) > ESTOP_BODY_CAP_BYTES:
            return {}
        chunks: list[bytes] = []
        size = 0
        async with asyncio.timeout(ESTOP_BODY_READ_TIMEOUT_S):
            async for chunk in request.stream():
                size += len(chunk)
                if size > ESTOP_BODY_CAP_BYTES:
                    return {}
                chunks.append(chunk)
        data = json.loads(b"".join(chunks).decode("utf-8")) if chunks else {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _estop_client(request: Request | None) -> Optional[str]:
    """The connection's peer address, which an open stop route's audit row is attributed to.

    Never a client-written header (``X-Client-Id`` is whatever the caller writes); never raises:
    a stop waits for no audit detail.
    """
    try:
        return request.client.host if request is not None and request.client else None
    except Exception:
        return None


def _audit_estop(action: str, details: dict[str, Any], client_id: Optional[str]) -> None:
    """Audit row for an open stop route; a failing store never changes the stop's response."""
    try:
        persistence.add_audit_log(action, client_id=client_id, details=details)
    except Exception:
        logger.exception("E-stop audit row %s could not be written", action)


@router.post("/control/emergency", response_model=ControlResponseV2, status_code=202)
async def control_emergency_v2(request: Request):
    """Trigger emergency stop with immediate hardware shutdown.

    Always available and independent of the request body: there is no body parameter, so
    FastAPI parses nothing before this runs (an invalid body used to answer 422 without
    latching). The latch is set and the hardware stop started BEFORE the body is read; the
    body only picks the reply shape and the audit principal (NAV-04, SEC20-05).
    """
    audit_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc)
    client = _estop_client(request)  # a peer read: taken before the first await
    stop = _start_estop("control_emergency")
    await asyncio.sleep(0)  # let the stop open the relays before anything else waits
    payload = await _read_estop_body(request)
    result = await asyncio.shield(stop)
    _raise_if_stop_unconfirmed(result)

    is_legacy = bool(payload.get("command"))
    session_context = None
    if not is_legacy:
        try:
            session_context = _resolve_manual_session(payload.get("session_id"))
        except Exception:
            session_context = None  # the stop happened; a missing session cannot deny it

    # If legacy payload with command field was sent, return 200 with integration-expected shape
    if is_legacy:
        legacy_payload = {
            "status": "EMERGENCY_STOP_ACTIVE",
            "motors_stopped": True,
            "blade_disabled": True,
            "emergency_stop_active": True,
            "timestamp": timestamp.isoformat(),
        }
        _audit_estop("control.emergency_stop", {"response": legacy_payload}, client)
        return JSONResponse(status_code=200, content=legacy_payload)

    response = ControlResponseV2(
        accepted=True,
        audit_id=audit_id,
        result="accepted",
        status_reason="EMERGENCY_STOP_TRIGGERED",
        safety_checks=["immediate_stop"],
        active_interlocks=["emergency_stop_override"],
        remediation={
            "message": "Emergency stop activated - all motors stopped",
            "docs_link": "/docs/OPERATIONS.md#emergency-stop-recovery",
        },
        telemetry_snapshot={
            "component_id": "drive_left",
            "status": "fault",
            "latency_ms": 0.0,
        },
        timestamp=timestamp.isoformat(),
    )

    # Audit the emergency stop
    audit_details: dict[str, Any] = {"response": response.model_dump()}
    if session_context and session_context.get("principal"):
        audit_details["principal"] = session_context["principal"]
    _audit_estop("control.emergency.triggered", audit_details, client)

    return response


@router.post("/control/emergency-stop")
async def control_emergency_stop_alias(request: Request = None):
    """Integration-friendly alias that always returns 200 and a simple flag."""
    client = _estop_client(request)
    _raise_if_stop_unconfirmed(await asyncio.shield(_start_estop("control_emergency_stop")))
    payload = {
        "emergency_stop_active": True,
        "motors_stopped": True,
        "blade_disabled": True,
        "remediation": {
            "message": "Emergency stop activated - all motors stopped",
            "docs_link": "/docs/OPERATIONS.md#emergency-stop-recovery",
        },
    }
    _audit_estop("control.emergency_stop", {"response": payload}, client)
    return JSONResponse(status_code=200, content=payload)


# ---------------------------------------------------------------------------
# Documentation hub
# ---------------------------------------------------------------------------


def _docs_root() -> Path:
    """Resolve the documentation root directory.

    Override with ``LAWNBERRY_DOCS_DIR``; otherwise use the repo ``docs/``.
    Tests monkeypatch this function to point at a temporary directory.
    """
    override = os.getenv("LAWNBERRY_DOCS_DIR")
    if override:
        return Path(override)
    candidate = Path(__file__).resolve().parents[3] / "docs"
    return candidate if candidate.exists() else Path("docs")


def _iter_doc_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.md") if p.is_file())


@router.get("/docs/list")
@bulk.route
def docs_list() -> list[dict[str, Any]]:
    """List available markdown documents with size and modification metadata."""
    root = _docs_root()
    items: list[dict[str, Any]] = []
    for path in _iter_doc_files(root):
        st = path.stat()
        items.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": st.st_size,
                "last_modified": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return items


@router.get("/docs/checksums")
@bulk.route
def docs_checksums() -> dict[str, Any]:
    """Return SHA-256 checksums for all documents for integrity verification."""
    root = _docs_root()
    checksums = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in _iter_doc_files(root)
    }
    return {"checksums": checksums}


@router.get("/docs/freshness")
@bulk.route
def docs_freshness() -> dict[str, Any]:
    """Report documentation age and flag entries older than 90 days as stale."""
    root = _docs_root()
    now = time.time()
    docs: list[dict[str, Any]] = []
    for path in _iter_doc_files(root):
        age_days = (now - path.stat().st_mtime) / 86400.0
        docs.append(
            {
                "path": path.relative_to(root).as_posix(),
                "age_days": age_days,
                "stale": age_days > 90,
            }
        )
    return {"docs": docs}


@router.get("/docs/bundle")
@bulk.route
def docs_bundle(simulate_checksum_mismatch: Optional[str] = Query(default=None)):
    """Return an offline documentation manifest with per-doc checksums.

    Surfaces offline readiness and (simulated) checksum-mismatch warnings via
    response headers so the operator UI can prompt remediation.
    """
    root = _docs_root()
    items: list[dict[str, Any]] = []
    for path in _iter_doc_files(root):
        content = path.read_bytes()
        st = path.stat()
        rel = path.relative_to(root).as_posix()
        title = rel
        for line in content.decode("utf-8", errors="ignore").splitlines():
            if line.strip().startswith("#"):
                title = line.lstrip("#").strip() or rel
                break
        items.append(
            {
                "doc_id": rel,
                "title": title,
                "version": "1.0.0",
                "last_updated": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                "checksum": hashlib.sha256(content).hexdigest(),
                "offline_available": True,
            }
        )
    headers = {"x-docs-offline-ready": "true" if items else "false"}
    if simulate_checksum_mismatch:
        headers["x-docs-checksum-warning"] = simulate_checksum_mismatch
    return JSONResponse(content={"items": items}, headers=headers)


@router.get("/docs/{doc_path:path}")
@bulk.route
def docs_get(doc_path: str):
    """Return a single markdown document, guarding against path traversal."""
    if "\x00" in doc_path or doc_path.startswith("/") or ".." in doc_path.split("/"):
        raise HTTPException(status_code=400, detail="Invalid document path")
    root = _docs_root()
    try:
        resolved = (root / doc_path).resolve()
        root_resolved = root.resolve()
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid document path") from exc
    # A path check, not a string prefix: ``docs-private`` starts with ``docs``.
    if not resolved.is_relative_to(root_resolved):
        raise HTTPException(status_code=403, detail="Path traversal detected")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Document not found")
    return PlainTextResponse(resolved.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Verification artifacts
# ---------------------------------------------------------------------------

_known_requirements_cache: Optional[set[str]] = None


def _known_requirements() -> set[str]:
    """Collect the requirement IDs (FR-NNN) referenced by the spec/docs."""
    global _known_requirements_cache
    if _known_requirements_cache is not None:
        return _known_requirements_cache
    found: set[str] = set()
    repo_root = Path(__file__).resolve().parents[3]
    for sub in ("spec", "specs", ".specify", "docs"):
        directory = repo_root / sub
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".yaml", ".yml", ".json", ".txt"}:
                try:
                    found.update(re.findall(r"FR-\d{3}", path.read_text(errors="ignore")))
                except Exception:
                    continue
    if not found:
        found = {f"FR-{i:03d}" for i in range(1, 51)}
    _known_requirements_cache = found
    return found


@router.post(
    "/verification-artifacts", status_code=201, dependencies=[Depends(require_operator_auth)]
)
@bulk.route
def post_verification_artifact(body: dict):
    """Record a verification artifact, enforcing requirement traceability."""
    linked = body.get("linked_requirements") or []
    if not linked:
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "MISSING_REQUIREMENTS",
                "detail": "At least one linked requirement is required",
                "remediation_url": "/docs/field-validation-protocol.md#traceability",
            },
        )

    known = _known_requirements()
    unknown = [req for req in linked if req not in known]
    if unknown:
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "UNKNOWN_REQUIREMENT",
                "detail": f"Unknown requirement IDs: {', '.join(unknown)}",
                "unknown": unknown,
            },
        )

    artifact_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    record = {
        "artifact_id": artifact_id,
        "created_at": created_at,
        "type": body.get("type"),
        "location": body.get("location"),
        "summary": body.get("summary"),
        "linked_requirements": linked,
        "created_by": body.get("created_by"),
        "metadata": body.get("metadata"),
    }
    persistence.add_audit_log(
        "verification.artifact",
        details={"artifact_id": artifact_id, "linked_requirements": linked},
    )
    return JSONResponse(status_code=201, content=record)
