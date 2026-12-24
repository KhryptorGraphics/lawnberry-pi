"""Settings endpoints (v2).

Exposes the operator-facing settings surface consumed by the Vue dashboard:

- ``/settings``                — the versioned settings profile (optimistic concurrency)
- ``/settings/system``         — system view with HTTP caching (Last-Modified / 304)
- ``/settings/security``       — authentication security level
- ``/settings/maps``           — map provider + API key management
- ``/settings/remote-access``  — remote access provider toggles
- ``/settings/gps-policy``     — the mission fix gate's position limits (nav/fix_limits.py)
- ``/settings/schema``         — read-only: every known key, its type and when a change applies

Each store is JSON-file backed under the data directory so changes survive a
restart, with an in-memory cache for fast reads. The profile uses semantic
``profile_version`` strings and enforces latency + branding guardrails on write.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import UTC, datetime
from email.utils import format_datetime, parsedate_to_datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from ...core.log_redaction import keep_secrets, mask_secrets
from ...core.off_loop import store
from ...core.simulation import is_simulation_mode
from ...models.auth_security_config import SecurityLevel
from ...nav.gps_degradation import (
    GPS_POLICY_LIMITS,
    GPSDegradationConfig,
    GPSPolicy,
    GPSPolicyError,
    load_gps_policy,
    save_gps_policy,
)
from ..deps import require_operator_auth

router = APIRouter()


# --- Persistence helpers -----------------------------------------------------


def _data_dir() -> Path:
    base = os.getenv("LAWNBERRY_DATA_DIR", "./data")
    path = Path(base)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return path


def _load_store(filename: str, default: dict[str, Any]) -> dict[str, Any]:
    path = _data_dir() / filename
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                # Merge over defaults so newly added keys are always present.
                return {**default, **data}
        except Exception:
            pass
    return dict(default)


def _save_store(filename: str, data: dict[str, Any]) -> None:
    """Write the store atomically (temp file + rename). Raises OSError when it cannot."""
    path = _data_dir() / filename
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{filename}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(data, indent=2, default=str))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _persist(filename: str, data: dict[str, Any]) -> JSONResponse | None:
    """Save a store; a 500 response (never a silent 200) when the write fails."""
    try:
        _save_store(filename, data)
    except OSError as exc:
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"The setting could not be saved: {exc.strerror or 'write failed'}."
            },
        )
    return None


# --- Field table: one source for PUT validation and GET /settings/schema ----------------


def _f(key: str, kind: str, applies: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"key": key, "type": kind, "applies": applies, "applies_detail": detail, **extra}


def _choice_values(spec: dict[str, Any]) -> list[Any]:
    return [c["value"] if isinstance(c, dict) else c for c in spec.get("choices", [])]


def _problem(spec: dict[str, Any], value: Any) -> str | None:
    """Why ``value`` is not acceptable for ``spec`` (None when it is)."""
    kind, key = spec["type"], spec["key"]
    if kind == "enum":
        if isinstance(value, str) and value in _choice_values(spec):
            return None
        if "unsupported" in spec:
            return spec["unsupported"].format(value=value)
        return f"{key} must be one of: {', '.join(map(str, _choice_values(spec)))}."
    if kind == "boolean":
        return None if isinstance(value, bool) else f"{key} must be true or false."
    if kind == "string":
        return None if isinstance(value, str) else f"{key} must be text."
    if kind == "string_or_null":
        return None if value is None or isinstance(value, str) else f"{key} must be text or null."
    is_int = isinstance(value, int) and not isinstance(value, bool)
    is_num = is_int or (isinstance(value, float) and math.isfinite(value))
    lo, hi = spec.get("min"), spec.get("max")
    bounds = f" from {lo} to {hi}" if lo is not None else ""
    what = "an integer" if kind == "integer" else "a number"
    if (kind == "integer" and not is_int) or (kind == "number" and not is_num):
        return f"{key} must be {what}{bounds}."
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        return f"{key} must be {what}{bounds}."
    return None


def _validate(fields: list[dict[str, Any]], payload: dict[str, Any]) -> list[dict[str, str]]:
    """``[{"field", "message"}]`` for every known key in ``payload`` that is wrong.

    Keys the table does not list are stored as sent (the dashboard and older clients send
    more than the backend reads), so they are never an error here.
    """
    errors: list[dict[str, str]] = []
    for spec in fields:
        node: Any = payload
        parts = spec["key"].split(".")
        for depth, part in enumerate(parts):
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
            if depth < len(parts) - 1 and not isinstance(node, dict):
                parent = ".".join(parts[: depth + 1])
                msg = f"{parent} must be an object."
                if not any(e["field"] == parent for e in errors):
                    errors.append({"field": parent, "message": msg})
                node = None
                break
        else:
            problem = _problem(spec, node)
            if problem:
                errors.append({"field": spec["key"], "message": problem})
    return errors


def _rejected(errors: list[dict[str, str]]) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": errors[0]["message"], "errors": errors})


async def _put_group(
    request: Request, filename: str, default: dict[str, Any], fields: list[dict[str, Any]]
) -> Response:
    """Validate and save one settings group; the answer never holds a secret (mask_secrets)."""
    payload = await _json_object(request)
    if isinstance(payload, JSONResponse):
        return payload
    return await store.run(_update_group, payload, filename, default, fields)


def _update_group(
    payload: dict[str, Any],
    filename: str,
    default: dict[str, Any],
    fields: list[dict[str, Any]],
) -> Response:
    current = _load_store(filename, default)
    # First: an omitted, empty or masked secret is the stored one, before it is validated.
    payload = keep_secrets(current, payload)
    if errors := _validate(fields, payload):
        return _rejected(errors)
    updated = {**current, **payload}
    failed = _persist(filename, updated)
    return failed or JSONResponse(status_code=200, content=mask_secrets(updated))


async def _json_object(request: Request) -> dict[str, Any] | JSONResponse:
    """The request body as a dict, or the 422 answer for a body that is not a JSON object."""
    try:
        body = json.loads(await request.body() or b"null")
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return _rejected([{"field": "", "message": "The request body must be a JSON object."}])
    return body


# --- Branding checksum -------------------------------------------------------


def _branding_checksum() -> str:
    """SHA-256 of the canonical branding asset (64 hex chars).

    Used to detect tampering/mismatch of the deployed branding bundle.
    """
    for candidate in ("branding/LawnBerryPi_logo.png", "LawnBerryPi_logo.png"):
        asset = Path(candidate)
        if asset.exists():
            try:
                return hashlib.sha256(asset.read_bytes()).hexdigest()
            except Exception:
                break
    # Stable fallback so the field is always a valid 64-hex string.
    return hashlib.sha256(b"lawnberry-branding").hexdigest()


# --- Settings profile (/settings) -------------------------------------------

_PROFILE_FILE = "settings_profile_v2.json"


def _default_profile() -> dict[str, Any]:
    return {
        "profile_version": "1.0.0",
        "hardware": {
            "platform": "pi5",
            "ai_accelerator": "hailo8l",
        },
        "network": {
            "hostname": "lawnberry.local",
            "backend_port": int(os.getenv("BACKEND_PORT", "8081")),
        },
        "telemetry": {
            "cadence_hz": 5,
            "latency_targets": {"pi5_ms": 250, "pi4b_ms": 350},
        },
        "simulation_mode": is_simulation_mode(),
        "ai_acceleration": "hailo8l",
        "branding_checksum": _branding_checksum(),
    }


def _parse_semver(value: Any) -> tuple[int, int, int] | None:
    try:
        major, minor, patch = str(value).split(".")
        return int(major), int(minor), int(patch)
    except Exception:
        return None


@router.get("/settings")
@store.route
def get_settings() -> dict[str, Any]:
    profile = _load_store(_PROFILE_FILE, _default_profile())
    # Keep the branding checksum aligned with the current asset.
    profile["branding_checksum"] = _branding_checksum()
    # Provide a category view for clients that group settings by area.
    profile["categories"] = {
        "telemetry": profile.get("telemetry", {}),
        "control": {},
        "maps": _load_store(_MAPS_FILE, _default_maps()),
        "camera": {},
        "ai": {"acceleration": profile.get("ai_acceleration")},
        "system": {"simulation_mode": profile.get("simulation_mode")},
    }
    return mask_secrets(profile)


@router.put("/settings", dependencies=[Depends(require_operator_auth)])
@store.route
def put_settings(payload: dict) -> Response:
    current = _load_store(_PROFILE_FILE, _default_profile())
    payload = keep_secrets(current, payload)
    current_version = current.get("profile_version", "1.0.0")

    incoming_version = payload.get("profile_version")
    incoming = _parse_semver(incoming_version)
    active = _parse_semver(current_version)
    # Optimistic concurrency: an update must carry a strictly newer version.
    if incoming is None or (active is not None and incoming <= active):
        return JSONResponse(
            status_code=409,
            content={
                "error_code": "PROFILE_VERSION_CONFLICT",
                "current_version": current_version,
                "detail": "Submitted profile_version is not newer than the active profile",
            },
        )

    # Latency guardrails: Pi 5 <= 250 ms, Pi 4B <= 350 ms.
    latency = (payload.get("telemetry") or {}).get("latency_targets") or {}
    pi5 = latency.get("pi5_ms")
    pi4b = latency.get("pi4b_ms")
    if (pi5 is not None and pi5 > 250) or (pi4b is not None and pi4b > 350):
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "LATENCY_GUARDRAIL_EXCEEDED",
                "detail": "Telemetry latency targets exceed platform guardrails",
                "limits": {"pi5_ms": 250, "pi4b_ms": 350},
            },
        )

    # Branding integrity.
    expected_checksum = _branding_checksum()
    if payload.get("branding_checksum") not in (None, expected_checksum):
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "BRANDING_ASSET_MISMATCH",
                "detail": "Branding checksum does not match the deployed asset",
                "remediation_url": "/docs/installation-setup-guide.md#branding-assets",
            },
        )

    updated_at = datetime.now(UTC).isoformat()
    stored = {
        **current,
        **payload,
        "branding_checksum": expected_checksum,
        "updated_at": updated_at,
    }
    failed = _persist(_PROFILE_FILE, stored)
    if failed:
        return failed
    return JSONResponse(status_code=200, content=mask_secrets(stored))


# --- System view with HTTP caching (/settings/system) -----------------------


# A profile nobody has saved yet has not changed since this process started. Answering "now"
# instead made every conditional request a second later look modified, so it never got a 304.
_UNSAVED_PROFILE_SINCE = datetime.now(UTC).replace(microsecond=0)


def _profile_last_modified() -> datetime:
    path = _data_dir() / _PROFILE_FILE
    if path.exists():
        try:
            return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).replace(microsecond=0)
        except Exception:
            pass
    return _UNSAVED_PROFILE_SINCE


@router.get("/settings/system")
@store.route
def get_settings_system(request: Request) -> Response:
    profile = _load_store(_PROFILE_FILE, _default_profile())
    last_modified = _profile_last_modified()

    ims = request.headers.get("If-Modified-Since")
    if ims:
        try:
            since = parsedate_to_datetime(ims)
            if since.tzinfo is None:
                since = since.replace(tzinfo=UTC)
            if last_modified <= since:
                return Response(
                    status_code=304,
                    headers={"Last-Modified": format_datetime(last_modified, usegmt=True)},
                )
        except Exception:
            pass

    return JSONResponse(
        status_code=200,
        content=mask_secrets(profile),
        headers={"Last-Modified": format_datetime(last_modified, usegmt=True)},
    )


_NOT_READ = "Stored and shown on Settings; nothing in the backend or dashboard acts on it."

_SYSTEM_FIELDS = [
    _f(
        "profile_version",
        "string",
        "immediately",
        "PUT /settings compares it with the profile_version it receives (put_settings).",
    ),
    _f(
        "telemetry.cadence_hz",
        "integer",
        "stored_only",
        "Shown read-only in SettingsView.vue (profile.telemetry.cadence_hz). The live rate is "
        "websocket_hub.telemetry_cadence_hz, changed only by WebSocketHub.set_cadence.",
        min=1,
        max=10,
        unit="Hz",
    ),
    _f(
        "telemetry.latency_targets.pi5_ms",
        "integer",
        "stored_only",
        "Only PUT /settings checks it against its 250 ms guardrail; shown in SettingsView.vue.",
        min=1,
        max=250,
        unit="ms",
    ),
    _f(
        "telemetry.latency_targets.pi4b_ms",
        "integer",
        "stored_only",
        "Only PUT /settings checks it against its 350 ms guardrail; shown in SettingsView.vue.",
        min=1,
        max=350,
        unit="ms",
    ),
    _f("network.hostname", "string", "stored_only", _NOT_READ),
    _f(
        "network.backend_port",
        "integer",
        "stored_only",
        "Does not move the server: the port comes from BACKEND_PORT / the uvicorn command line.",
        min=1,
        max=65535,
    ),
    _f("hardware.platform", "string", "stored_only", _NOT_READ),
    _f("hardware.ai_accelerator", "string", "stored_only", _NOT_READ),
    _f("ai_acceleration", "string", "stored_only", _NOT_READ),
    _f(
        "simulation_mode",
        "boolean",
        "stored_only",
        "Does not switch simulation: SIM_MODE is read from the environment at startup. This "
        "value only echoes the environment when the profile was first created.",
    ),
    _f(
        "ui.unit_system",
        "enum",
        "immediately",
        "frontend/src/stores/preferences.ts (extractUnitFromSettings) reads ui.unit_system from "
        "GET /settings when App.vue and DashboardView.vue call syncWithServer(); "
        "SettingsView.vue applies it as soon as the selector changes.",
        choices=["metric", "imperial"],
    ),
]


@router.put("/settings/system", dependencies=[Depends(require_operator_auth)])
async def put_settings_system(request: Request) -> Response:
    """Apply a partial system settings update (e.g. telemetry cadence)."""
    payload = await _json_object(request)
    if isinstance(payload, JSONResponse):
        return payload
    return await store.run(_update_system, payload)


def _update_system(payload: dict[str, Any]) -> Response:
    profile = _load_store(_PROFILE_FILE, _default_profile())
    payload = keep_secrets(profile, payload)
    if errors := _validate(_SYSTEM_FIELDS, payload):
        return _rejected(errors)
    for key, value in payload.items():
        if key in profile and isinstance(profile.get(key), dict) and isinstance(value, dict):
            profile[key] = {**profile[key], **value}
        else:
            profile[key] = value
    profile["updated_at"] = datetime.now(UTC).isoformat()
    failed = _persist(_PROFILE_FILE, profile)
    if failed:
        return failed
    try:
        from ...core.persistence import persistence

        persistence.add_audit_log("settings.update", details={"changes": list(payload.keys())})
    except Exception:
        pass
    return JSONResponse(status_code=200, content=mask_secrets(profile))


# --- Security level (/settings/security) ------------------------------------

_SECURITY_FILE = "settings_security_v2.json"
_SECURITY_LEVELS = {"password_only", "password_totp", "google_auth", "cloudflare_tunnel_auth"}
_SECURITY_LEVEL_ENUM = {
    "password_only": SecurityLevel.PASSWORD,
    "password_totp": SecurityLevel.TOTP,
    "google_auth": SecurityLevel.GOOGLE_OAUTH,
    "cloudflare_tunnel_auth": SecurityLevel.TUNNEL_AUTH,
}


def _default_security() -> dict[str, Any]:
    return {"level": "password_only"}


def get_security_level() -> SecurityLevel:
    """The single source of truth for the configured security level.

    Reads the same persisted store /settings/security serves, so manual-unlock
    enforcement (auth.py) can never diverge from what the frontend was told.
    """
    level = _load_store(_SECURITY_FILE, _default_security()).get("level")
    return _SECURITY_LEVEL_ENUM.get(level, SecurityLevel.PASSWORD)


@router.get("/settings/security")
@store.route
def get_settings_security() -> dict[str, Any]:
    return mask_secrets(_load_store(_SECURITY_FILE, _default_security()))


_SECURITY_FIELDS = [
    _f(
        "level",
        "enum",
        "immediately",
        "get_security_level() (settings.py) reads the store on every call; "
        "the login handler in api/routers/auth.py calls it on each login to pick the "
        "sign-in method.",
        choices=sorted(_SECURITY_LEVELS),
        unsupported="Unsupported security level: {value}",
        default="password_only",
    ),
]


@router.put("/settings/security", dependencies=[Depends(require_operator_auth)])
async def put_settings_security(request: Request) -> Response:
    return await _put_group(request, _SECURITY_FILE, _default_security(), _SECURITY_FIELDS)


# --- Map provider settings (/settings/maps) ---------------------------------

_MAPS_FILE = "settings_maps_v2.json"
# "google" is still accepted so older saved files and clients keep working; the dashboard
# only loads open imagery (owner decision), so it is marked deprecated in the schema.
_MAP_PROVIDERS = {
    "osm": {},
    "google": {"deprecated": True, "note": "Not used: the dashboard only loads open imagery."},
}
_MAP_STYLES = ["satellite", "standard", "terrain", "hybrid"]


def _default_maps() -> dict[str, Any]:
    return {"provider": "osm", "style": "satellite", "bypass_external": False, "api_key": None}


@router.get("/settings/maps")
@store.route
def get_settings_maps() -> dict[str, Any]:
    return mask_secrets(_load_store(_MAPS_FILE, _default_maps()))


_MAPS_READERS = (
    "frontend/src/components/mission/MissionMap.vue (loadMapsSettings) and "
    "frontend/src/views/MapsView.vue (loadSettings) read GET /settings/maps each "
    "time the view opens; no restart."
)
_MAPS_FIELDS = [
    _f(
        "provider",
        "enum",
        "immediately",
        _MAPS_READERS,
        choices=[{"value": name, **extra} for name, extra in _MAP_PROVIDERS.items()],
        unsupported="Unsupported map provider: {value}",
        default="osm",
    ),
    _f(
        "style",
        "enum",
        "immediately",
        _MAPS_READERS + " Open imagery picks its tiles from it (getOsmTileLayer).",
        choices=_MAP_STYLES,
        default="satellite",
    ),
    _f(
        "bypass_external",
        "boolean",
        "stored_only",
        "Nothing reads it (no reader in backend/src or frontend/src).",
        default=False,
    ),
    _f(
        "api_key",
        "string_or_null",
        "stored_only",
        "Only the deprecated Google provider path uses it (MissionMap.vue loadGoogleMapsApi); "
        "open imagery needs no key. Never returned: GET answers "
        '{"configured": bool, "hint": last 4 characters or null}; a write that omits it, or '
        'sends null, "" or that object, keeps the stored key; {"clear": true} removes it.',
        default=None,
    ),
]


@router.put("/settings/maps", dependencies=[Depends(require_operator_auth)])
async def put_settings_maps(request: Request) -> Response:
    return await _put_group(request, _MAPS_FILE, _default_maps(), _MAPS_FIELDS)


# --- Remote access settings (/settings/remote-access) -----------------------

_REMOTE_FILE = "settings_remote_access_v2.json"
_REMOTE_PROVIDERS = {"disabled", "cloudflare", "ngrok", "custom"}


def _default_remote_access() -> dict[str, Any]:
    return {"enabled": False, "provider": "disabled"}


@router.get("/settings/remote-access")
@store.route
def get_settings_remote_access() -> dict[str, Any]:
    return mask_secrets(_load_store(_REMOTE_FILE, _default_remote_access()))


_REMOTE_DETAIL = (
    "Nothing reads this store: services/remote_access_service.py and "
    "cli/remote_access_daemon.py use config/remote_access.json (REMOTE_ACCESS_CONFIG_PATH), "
    "so saving here does not start or stop a tunnel."
)
_REMOTE_FIELDS = [
    _f(
        "enabled",
        "boolean",
        "stored_only",
        _REMOTE_DETAIL,
        default=False,
    ),
    _f(
        "provider",
        "enum",
        "stored_only",
        _REMOTE_DETAIL,
        choices=sorted(_REMOTE_PROVIDERS),
        unsupported="Unsupported remote access provider: {value}",
        default="disabled",
    ),
]


@router.put("/settings/remote-access", dependencies=[Depends(require_operator_auth)])
async def put_settings_remote_access(request: Request) -> Response:
    return await _put_group(request, _REMOTE_FILE, _default_remote_access(), _REMOTE_FIELDS)


# --- GPS policy: the mission fix gate (/settings/gps-policy) ------------------------------

_GPS_EFFECT = (
    "A saved, enabled policy is the mission fix gate: a position worse than max_accuracy_m "
    "holds the levers neutral and pauses the mission after max_fix_age_s; resume is explicit. "
    "It also sets the label the monitor reports. The policy can only tighten the gate: "
    "driving itself always needs an RTK fix (fixed, or float if config/limits.yaml "
    "autonomy_min_fix allows it), whatever accuracy another fix type reports, and "
    "max_accuracy_m cannot be set above 2 m (a larger saved value is read as 2 m)."
)
_GPS_DETAIL = (
    "Two readers, neither needs a restart. The mission fix gate (nav/fix_limits.py "
    "FixLimitsCache, consulted on every drive tick by services/navigation_fix.py) reads "
    "gps_policy_v2.json at most once a second: a saved, enabled policy sets its accuracy limit "
    "and its hold before the pause; off, or never saved, the gate uses config/limits.yaml "
    "(position_max_accuracy_m, sensor_loss_grace_s). The GPS-loss monitor "
    "(nav/gps_degradation.py) re-reads it on every tick, about once a second."
)
_GPS_FIELDS = [
    _f(
        "max_accuracy_m",
        "number",
        "immediately",
        _GPS_DETAIL,
        unit="m",
        **{k: GPS_POLICY_LIMITS["max_accuracy_m"][k] for k in ("min", "max", "default")},
    ),
    _f(
        "max_fix_age_s",
        "number",
        "immediately",
        _GPS_DETAIL
        + " In the fix gate it is how long a lost or degraded position holds the levers at "
        "neutral before the mission pauses (time lost inside the sliding window adds up). The "
        "monitor compares it with the age of RobotState.last_updated, not of a GPS fix.",
        unit="s",
        **{k: GPS_POLICY_LIMITS["max_fix_age_s"][k] for k in ("min", "max", "default")},
    ),
    _f("enabled", "boolean", "immediately", _GPS_DETAIL, default=True),
]


def _gps_policy_view(policy: GPSPolicy) -> dict[str, Any]:
    return {
        "max_accuracy_m": policy.max_accuracy_m,
        "max_fix_age_s": policy.max_fix_age_s,
        "enabled": policy.enabled,
        "limits": {k: dict(v) for k, v in GPS_POLICY_LIMITS.items()},
        "applies": "immediately",
        "effect": _GPS_EFFECT,
        "monitor": {"check_interval_s": GPSDegradationConfig().check_interval_s},
        "updated_at": policy.updated_at,
    }


@router.get("/settings/gps-policy")
@store.route
def get_settings_gps_policy() -> dict[str, Any]:
    return _gps_policy_view(load_gps_policy())


@router.put("/settings/gps-policy", dependencies=[Depends(require_operator_auth)])
async def put_settings_gps_policy(request: Request) -> Response:
    payload = await _json_object(request)
    if isinstance(payload, JSONResponse):
        return payload
    try:
        policy = await store.run(save_gps_policy, payload)
    except GPSPolicyError as exc:
        return _rejected(exc.errors)
    except OSError as exc:
        return JSONResponse(
            status_code=500,
            content={"detail": f"The policy could not be saved: {exc.strerror or 'write failed'}."},
        )
    return JSONResponse(status_code=200, content=_gps_policy_view(policy))


# --- Schema (/settings/schema) -----------------------------------------------------------


def _with_defaults(fields: list[dict[str, Any]], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    """Copies of ``fields`` with ``default`` filled from the store's default dict if missing."""
    out = []
    for spec in fields:
        row = {k: v for k, v in spec.items() if k != "unsupported"}
        if "default" not in row:
            node: Any = defaults
            for part in spec["key"].split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if node is not None:
                row["default"] = node
        out.append(row)
    return out


@router.get("/settings/schema")
@store.route
def get_settings_schema() -> dict[str, Any]:
    """Every key the backend validates or that something reads, and when a change applies."""
    groups = {
        "system": (_SYSTEM_FIELDS, _default_profile(), "/api/v2/settings/system"),
        "security": (_SECURITY_FIELDS, _default_security(), "/api/v2/settings/security"),
        "remote_access": (
            _REMOTE_FIELDS,
            _default_remote_access(),
            "/api/v2/settings/remote-access",
        ),
        "maps": (_MAPS_FIELDS, _default_maps(), "/api/v2/settings/maps"),
        "gps_policy": (_GPS_FIELDS, {}, "/api/v2/settings/gps-policy"),
    }
    return {
        "groups": {
            name: {"endpoint": endpoint, "fields": _with_defaults(fields, defaults)}
            for name, (fields, defaults, endpoint) in groups.items()
        },
        "note": (
            "Keys not listed are stored as sent but nothing validates or reads them. "
            "applies: immediately = read again without a restart; on_restart = read once at "
            "startup; stored_only = saved, but nothing acts on it."
        ),
    }
