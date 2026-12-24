"""Read-only diagnostics (v2): a status summary and a log viewer.

- ``GET /diagnostics/summary`` what the backend itself holds about each service, the E-stop
  latch and recent safety events. It reads existing objects; it initialises no hardware and
  creates no SensorManager.
- ``GET /diagnostics/logs``    the backend's rotating log file, newest first, redacted.

PATH-TRAVERSAL BOUNDARY: the client never supplies a path or a file name. ``file`` is checked
against ``LOG_FILES`` (a fixed set) and mapped to a name by the server; ``_log_path`` is the
only place a path is built.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ...core.log_redaction import redact_text
from ...core.off_loop import bulk
from ...core.simulation import is_simulation_mode
from ...safety.estop_handler import estop_active, latch_reason

router = APIRouter()

LOG_BASENAME = "lawnberry.log"
# The only files the log route can open: id -> file name inside the log directory.
LOG_FILES: dict[str, str] = {"current": LOG_BASENAME} | {
    str(n): f"{LOG_BASENAME}.{n}" for n in range(1, 6)
}
MAX_LINES = 500
MAX_BYTES_SCANNED = 1024 * 1024
MAX_MESSAGE_CHARS = 2000
MAX_QUERY_CHARS = 100
_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
_SAFETY_LIMIT = 50
_AUDIT_TRIGGERS = {"control.emergency_stop", "control.emergency.triggered"}
_AUDIT_LATCH, _AUDIT_CLEAR = "estop.latch", "estop.clear"  # safety/estop_handler.py


def _bad(field: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": message, "errors": [{"field": field, "message": message}]},
    )


# --- logs ------------------------------------------------------------------------------------


def _log_dir() -> Path:
    return Path(os.getenv("LAWNBERRY_LOG_DIR") or "logs")


def _log_path(file_id: str) -> Path:
    """The path for a validated ``file_id`` (a key of LOG_FILES), never client text."""
    return _log_dir() / LOG_FILES[file_id]


def _open_log(path: Path):
    return open(path, "rb")


def _file_row(file_id: str) -> dict[str, Any]:
    try:
        size = _log_path(file_id).stat().st_size
        return {"id": file_id, "exists": True, "size_bytes": size}
    except OSError:
        return {"id": file_id, "exists": False, "size_bytes": 0}


def _entry(offset: int, raw: bytes) -> tuple[dict[str, Any], int]:
    """(line entry, redaction count) for one raw log line."""
    text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except ValueError:
        pass
    if isinstance(parsed, dict):
        body = parsed.get("message")
        body = body if isinstance(body, str) else json.dumps(body, default=str)
        message, n = redact_text(body)
        entry: dict[str, Any] = {
            "offset": offset,
            "timestamp": parsed.get("timestamp"),
            "level": parsed.get("level"),
            "logger": parsed.get("logger"),
            "message": message,
        }
    else:
        message, n = redact_text(text)
        entry = {
            "offset": offset,
            "timestamp": None,
            "level": None,
            "logger": None,
            "message": message,
            "raw": message,
        }
    if len(entry["message"]) > MAX_MESSAGE_CHARS:
        entry["message"] = entry["message"][:MAX_MESSAGE_CHARS]
        entry["message_truncated"] = True
    if "raw" in entry:
        entry["raw"] = entry["message"]
    return entry, n


def _parse_logs_query(request: Request) -> dict[str, Any] | JSONResponse:
    qp = request.query_params
    file_id = qp.get("file", "current")
    if file_id not in LOG_FILES:
        return _bad("file", f"file must be one of: {', '.join(LOG_FILES)}.")
    level = qp.get("level")
    if level is not None and level not in _LEVELS:
        return _bad("level", f"level must be one of: {', '.join(_LEVELS)}.")
    query = qp.get("q")
    if query is not None and len(query) > MAX_QUERY_CHARS:
        return _bad("q", f"q must be at most {MAX_QUERY_CHARS} characters.")
    try:
        limit = int(qp.get("limit", "200"))
    except ValueError:
        limit = 0
    if not 1 <= limit <= MAX_LINES:
        return _bad("limit", f"limit must be a whole number from 1 to {MAX_LINES}.")
    before = qp.get("before")
    if before is not None:
        try:
            before_n = int(before)
        except ValueError:
            before_n = -1
        if before_n < 0:
            return _bad("before", "before must be a byte offset, 0 or more.")
        before = before_n
    return {"file": file_id, "level": level, "q": query, "limit": limit, "before": before}


def _wanted(entry: dict[str, Any], level: str | None, query: str | None) -> bool:
    if level is not None:
        have = _LEVELS.get(str(entry.get("level") or "").upper())
        if have is None or have < _LEVELS[level]:
            return False
    # The search runs on the redacted text, so it cannot be used to probe a secret.
    return query is None or query.lower() in entry["message"].lower()


@router.get("/diagnostics/logs")
@bulk.route
def get_logs(request: Request) -> JSONResponse:
    params = _parse_logs_query(request)
    if isinstance(params, JSONResponse):
        return params
    file_id, level, query, limit = (params[k] for k in ("file", "level", "q", "limit"))
    files = [_file_row(fid) for fid in LOG_FILES]
    row = next(f for f in files if f["id"] == file_id)
    body: dict[str, Any] = {
        "file": file_id,
        "exists": row["exists"],
        "size_bytes": row["size_bytes"],
        "lines": [],
        "next_before": None,
        "truncated": False,
        "redactions": 0,
        "match": {"level": level, "level_match": "at_or_above", "q": query},
        "limits": {"max_lines": MAX_LINES, "max_bytes_scanned": MAX_BYTES_SCANNED},
        "files": files,
    }
    if not row["exists"]:
        return JSONResponse(body)

    size = row["size_bytes"]
    end = size if params["before"] is None else min(params["before"], size)
    start = max(0, end - MAX_BYTES_SCANNED)
    try:
        with _open_log(_log_path(file_id)) as fh:
            fh.seek(start)
            chunk = fh.read(end - start)
    except OSError:
        body["exists"] = False
        return JSONResponse(body)

    # Cut the window into whole lines; a partial first line is not scanned.
    skip = 0
    if start > 0:
        nl = chunk.find(b"\n")
        skip = len(chunk) if nl < 0 else nl + 1
    lines: list[tuple[int, bytes]] = []
    pos = skip
    while pos < len(chunk):
        nl = chunk.find(b"\n", pos)
        stop = len(chunk) if nl < 0 else nl + 1
        if chunk[pos:stop].strip():
            lines.append((start + pos, chunk[pos:stop]))
        pos = stop

    redactions = 0
    kept: list[dict[str, Any]] = []
    stopped_at: int | None = None
    for offset, raw in reversed(lines):  # newest first
        entry, n = _entry(offset, raw)
        if not _wanted(entry, level, query):
            continue
        redactions += n
        kept.append(entry)
        if len(kept) >= limit:
            stopped_at = offset
            break
    if stopped_at is not None:
        body["next_before"] = stopped_at if stopped_at > 0 else None
    elif start > 0:  # the byte cap ended the scan; older bytes were not looked at
        body["next_before"] = start + skip if skip < len(chunk) else start
    body["lines"] = kept
    body["redactions"] = redactions
    body["truncated"] = body["next_before"] is not None
    return JSONResponse(body)


# --- summary ---------------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _read_commit(root: Path) -> tuple[str | None, str | None]:
    """(sha, note) from .git without running git; (None, why) when it cannot be read."""
    try:
        git = root / ".git"
        if git.is_file():  # a worktree: ".git" holds "gitdir: <path>"
            git = Path(git.read_text().split(":", 1)[1].strip())
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head, None
        ref = head.split(":", 1)[1].strip()
        common = git
        if (git / "commondir").exists():
            common = (git / (git / "commondir").read_text().strip()).resolve()
        for base in (git, common):
            if (base / ref).exists():
                return (base / ref).read_text().strip(), None
        for line in (common / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0], None
        return None, f"The ref {ref} is not in this checkout."
    except (OSError, IndexError, ValueError) as exc:
        return None, f"No readable .git next to the backend ({type(exc).__name__})."


def _uptime() -> tuple[float | None, str]:
    """(seconds, where it came from): the app's own start clock, else the process start time."""
    try:
        from .maintenance import _app_start_time

        return round(max(0.0, time.time() - _app_start_time), 1), "api/routers/maintenance.py"
    except ImportError:
        pass
    try:
        import psutil

        started = psutil.Process(os.getpid()).create_time()
        return round(max(0.0, time.time() - started), 1), "process start time (psutil)"
    except Exception:  # noqa: BLE001
        return None, "no uptime clock could be read"


def _backend_block(request: Request) -> dict[str, Any]:
    sha, note = _read_commit(_repo_root())
    uptime, uptime_source = _uptime()
    block: dict[str, Any] = {
        "version": request.app.version,
        "version_source": "FastAPI app version (backend/src/main.py)",
        "commit": sha,
        "uptime_s": uptime,
        "uptime_source": uptime_source,
        "sim_mode": is_simulation_mode(),
        "pid": os.getpid(),
        "python": platform.python_version(),
    }
    if note:
        block["commit_note"] = note
    return block


def _svc(sid: str, name: str, state: str, detail: str | None, source: str, ok: bool = True):
    return {
        "id": sid,
        "name": name,
        "state": state,
        "detail": detail,
        "available": ok,
        "source": source,
    }


def _unknown(sid: str, name: str, why: str, source: str) -> dict[str, Any]:
    return _svc(sid, name, "unknown", why, source, ok=False)


def _text(value: Any) -> str:
    return str(getattr(value, "value", value))


_SENSOR_ROWS = (
    ("gps", "GPS", "gps_status", "gps"),
    ("imu", "IMU", "imu_status", "imu"),
    ("power", "Power monitor", "power_status", "power"),
)
_WEATHER = ("weather", "Weather (BME280 only)")


async def _sensor_services() -> list[dict[str, Any]]:
    """gps, imu, power and weather from the SensorManager that already exists, if any."""
    from ...services.websocket_hub import websocket_hub

    manager = getattr(websocket_hub, "_sensor_manager", None)
    if manager is None:
        why = "The sensor manager has not been created yet, so no sensor state is held."
        rows = [_unknown(i, n, why, f"sensor_manager.{attr}") for i, n, _, attr in _SENSOR_ROWS]
        return [*rows, _unknown(*_WEATHER, why, "sensor_manager.environmental")]
    from .sensors import power_bus_fault

    status = await manager.get_sensor_status()
    out = []
    for sid, name, key, attr in _SENSOR_ROWS:
        detail = None
        if sid == "gps":  # why there is no GNSS driver, when there is none
            detail = status.get("gps_reason") or f"gps_mode={status.get('gps_mode')}"
        elif sid == "power":  # e.g. "I2C bus 1 is not enabled on this computer"
            detail = power_bus_fault(getattr(manager, "power", None))
        out.append(
            _svc(sid, name, _text(status.get(key, "unknown")), detail, f"sensor_manager.{attr}")
        )
    out.append(
        _svc(
            *_WEATHER,
            _text(manager.environmental.status),
            "No OpenWeather: the weather routes pass no coordinates, so nothing is sent out.",
            "sensor_manager.environmental.status",
        )
    )
    return out


async def _camera() -> dict[str, Any]:
    from ...services import camera_ipc_client

    # The path this backend opens (camera_ipc_client.SOCKET_PATH; the camera service has its
    # own copy of the same literal), so a mismatch shows here instead of as a bare "offline".
    sock = f"socket {camera_ipc_client.SOCKET_PATH}"
    src = "camera_ipc_client.send_command('get_status')"
    result = await asyncio.wait_for(camera_ipc_client.send_command("get_status"), timeout=6)
    if result.get("unavailable"):
        why = f"{camera_ipc_client.UNAVAILABLE_DETAIL} ({sock})"
        return _unknown("camera", "Camera", why, src)
    data = result.get("data") or {}
    if result.get("status") != "success" or not isinstance(data, dict):
        return _unknown("camera", "Camera", str(result.get("error") or "No status returned."), src)
    return _svc(
        "camera",
        "Camera",
        _text(data.get("mode", "unknown")),
        f"active={data.get('is_active')}, clients={data.get('client_count')}, {sock}",
        src,
    )


def _controller_link() -> dict[str, Any]:
    from ...services import controller_link_service as cls

    src = "controller_link_service.status()"
    svc = cls._controller_link_service  # read the existing one; never construct it here
    if svc is None:
        return _unknown(
            "controller_link", "Controller link", "The service has not been created.", src
        )
    st = svc.status()
    detail = f"role={st.local.role}, source={st.source}, {st.peer.detail or ''}".strip(", ")
    return _svc("controller_link", "Controller link", _text(st.peer.status), detail, src)


async def _ntrip() -> dict[str, Any]:
    from ...services.websocket_hub import websocket_hub
    from .sensors import external_corrections_state

    fwd = getattr(websocket_hub, "_ntrip_forwarder", None)
    if fwd is not None:
        stats = fwd.get_stats()
        state = "connected" if stats.get("connected") else "disconnected"
        return _svc(
            "ntrip",
            "NTRIP corrections",
            state,
            f"{stats.get('host')}",
            "NtripForwarder.get_stats()",
        )
    ext = await asyncio.wait_for(external_corrections_state(), timeout=5)
    state = ext.get("state", "unknown")
    detail = (
        f"No NTRIP forwarder in this backend; corrections, if any, come from {ext.get('unit')}."
    )
    return _svc(
        "ntrip",
        "NTRIP corrections",
        state,
        detail,
        "sensors.external_corrections_state()",
        ok=state != "unknown",
    )


def _database() -> dict[str, Any]:
    from ...core.persistence import persistence

    with persistence.get_connection() as conn:
        conn.execute("SELECT 1")
    return _svc("database", "Database", "ok", None, "persistence.get_connection() SELECT 1")


def _telemetry() -> dict[str, Any]:
    from ...services.websocket_hub import websocket_hub

    state = "running" if getattr(websocket_hub, "_telemetry_task", None) else "idle"
    detail = (
        f"clients={len(websocket_hub.clients)}, cadence={websocket_hub.telemetry_cadence_hz} Hz"
    )
    return _svc("telemetry", "Telemetry stream", state, detail, "websocket_hub._telemetry_task")


async def _safe(ids: list[tuple[str, str]], source: str, call: Any) -> list[dict[str, Any]]:
    """Run one reader; whatever it raises becomes an explicit unknown for each service it feeds."""
    try:
        result = call()
        if asyncio.iscoroutine(result):
            result = await result
        return result if isinstance(result, list) else [result]
    except Exception as exc:  # noqa: BLE001 - a diagnostics route must not fail as a whole
        why, _ = redact_text(f"{type(exc).__name__}: {exc}")  # an error text can quote a secret
        return [_unknown(sid, name, why, source) for sid, name in ids]


async def _services() -> list[dict[str, Any]]:
    readers: list[tuple[list[tuple[str, str]], str, Any]] = [
        ([("camera", "Camera")], "camera_ipc_client", _camera),
        (
            [(i, n) for i, n, _, _ in _SENSOR_ROWS] + [_WEATHER],
            "sensor_manager",
            _sensor_services,
        ),
        ([("controller_link", "Controller link")], "controller_link_service", _controller_link),
        ([("ntrip", "NTRIP corrections")], "ntrip", _ntrip),
        ([("database", "Database")], "persistence", lambda: bulk.run(_database)),
        ([("telemetry", "Telemetry stream")], "websocket_hub", _telemetry),
    ]
    found: dict[str, dict[str, Any]] = {}
    for ids, source, call in readers:
        for row in await _safe(ids, source, call):
            found[row["id"]] = row
    order = (
        "camera",
        "gps",
        "imu",
        "controller_link",
        "power",
        "weather",
        "ntrip",
        "database",
        "telemetry",
    )
    return [found[sid] for sid in order]


def _iso(value: Any) -> str | None:
    """ISO-8601 UTC for an audit timestamp ("YYYY-MM-DD HH:MM:SS", UTC) or an ISO string."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace(" ", "T"))
    except ValueError:
        return value
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).isoformat()


async def _safety_events() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    try:
        from ...core.persistence import persistence

        for row in await bulk.run(persistence.load_audit_logs, limit=500):
            action, details = row.get("action"), row.get("details") or {}
            if action in (_AUDIT_LATCH, _AUDIT_CLEAR):
                latch = action == _AUDIT_LATCH
                held = details.get("latched_s")
                events.append(
                    {
                        "at": _iso(details.get("at")) or _iso(row.get("timestamp")),
                        "kind": "estop_latch" if latch else "estop_clear",
                        "reason": details.get("reason"),
                        "detail": f"latched from {details.get('source', 'unknown')}"
                        if latch
                        else f"cleared by {details.get('cleared_by', 'unknown')} after "
                        + (f"{held:g} s" if isinstance(held, (int, float)) else "an unknown time")
                        + " latched",
                        "source": "audit_log",
                    }
                )
            if row.get("action") in _AUDIT_TRIGGERS:
                events.append(
                    {
                        "at": _iso(row.get("timestamp")),
                        "kind": "estop_trigger",
                        "reason": None,
                        "detail": f"audit action {row['action']} (the audit row holds no reason)",
                        "source": "audit_log",
                    }
                )
    except Exception:  # noqa: BLE001
        pass
    try:
        from ...safety.safety_monitor import get_safety_monitor

        for evt in (await get_safety_monitor().snapshot()).get("recent_events", []):
            action = evt.get("action")
            if action in ("activate", "clear"):
                inter = evt.get("interlock") or {}
                events.append(
                    {
                        "at": _iso(evt.get("timestamp")),
                        "kind": f"interlock_{action}",
                        "reason": _text(inter.get("interlock_type", "unknown")),
                        "detail": f"interlock state {_text(inter.get('state', 'unknown'))}",
                        "source": "safety_monitor",
                    }
                )
    except Exception:  # noqa: BLE001
        pass
    events.sort(key=lambda e: e["at"] or "", reverse=True)
    return events[:_SAFETY_LIMIT]


_SAFETY_NOTE = (
    "estop_latch and estop_clear are the audit rows the E-stop handler writes on every edge "
    "of the one latch, whatever asked for it: reason, the entry point that latched or cleared "
    "it (a function name; with operator login off no person is known), the time, and on a "
    "clear how long it was latched (unknown for a latch that was restored after a restart). "
    "A row is missing only if the database could not be written at that moment; that is "
    "logged. estop_trigger rows are the older route-level rows (POST /api/v2/control/"
    "emergency and /api/v2/control/emergency-stop were called); they hold no reason and can "
    "sit next to an estop_latch for the same press. Interlock events come from the safety "
    "monitor's in-memory list (the last 100) and are lost on restart."
)


@router.get("/diagnostics/summary")
async def get_summary(request: Request) -> dict[str, Any]:
    return {
        "backend": await bulk.run(_backend_block, request),
        "services": await _services(),
        "estop": {"latched": estop_active(), "reason": latch_reason()},
        "safety_events": await _safety_events(),
        "safety_events_note": _SAFETY_NOTE,
        "generated_at": datetime.now(UTC).isoformat(),
    }
