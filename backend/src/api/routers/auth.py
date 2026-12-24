"""Auth router: login, token refresh, logout and profile, plus the manual-control unlock and its
status.
"""

import hashlib
import hmac
import logging
import os
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import pyotp
from fastapi import APIRouter, HTTPException, Request, WebSocket, status
from pydantic import BaseModel

from ...core.credential_policy import is_known_default_credential
from ...core.globals import _manual_control_sessions, _security_settings
from ...core.off_loop import store
from ...core.peer_address import client_host, request_peer_key
from ...core.simulation import is_simulation_mode
from ...models.auth_security_config import SecurityLevel
from ...models.user_session import UserSession
from ...services.auth_service import (
    PASSWORDS,
    AuthenticationError,
    operator_auth_required,
    primary_auth_service,
)
from .settings import get_security_level

logger = logging.getLogger(__name__)
router = APIRouter()

# Security settings (auth levels, MFA options)
# This was in rest.py as _security_settings.
# I should probably move this to a service or keep it here if it's only used here.
# It is used in manual unlock logic.
# Security settings (auth levels, MFA options)
# Imported from globals.py


# Models
class ManualUnlockRequest(BaseModel):
    method: str | None = None
    password: str | None = None
    totp_code: str | None = None


class ManualUnlockResponse(BaseModel):
    authorized: bool
    session_id: str
    expires_at: str
    principal: str | None = None
    source: str = "manual_control"


class ManualUnlockStatusResponse(BaseModel):
    authorized: bool
    session_id: str | None = None
    expires_at: str | None = None
    principal: str | None = None
    reason: str | None = None


class AuthLoginRequest(BaseModel):
    # Support both shared-credential and username/password payloads
    credential: str | None = None
    username: str | None = None
    password: str | None = None


class UserOut(BaseModel):
    id: str
    username: str
    role: str = "admin"
    created_at: datetime = datetime.now(UTC)


class AuthResponse(BaseModel):
    # Back-compat fields
    access_token: str
    token_type: str = "bearer"
    expires_in: int = 3600
    user: UserOut
    # Contract-required convenience fields
    token: str
    expires_at: datetime


class RefreshResponse(BaseModel):
    access_token: str
    token: str
    token_type: str = "bearer"
    expires_in: int = 3600
    expires_at: datetime


# Helpers
def _manual_session_expiry(default_minutes: int | None = None) -> datetime:
    now = datetime.now(UTC)
    minutes = default_minutes or 60
    try:
        minutes = int(minutes)
    except Exception:
        minutes = 60
    return now + timedelta(minutes=max(1, minutes))


def _manual_session_key() -> str:
    # Random: the id is a credential (X-Session-Id), never derived from the password.
    return f"manual-{secrets.token_urlsafe(24)}"


def _store_manual_session(seed: str, expires_at: datetime, principal: str | None) -> dict[str, Any]:
    # Garbage collect expired sessions first
    now = datetime.now(UTC)
    for key in list(_manual_control_sessions.keys()):
        if _manual_control_sessions[key]["expires_at"] <= now:
            _manual_control_sessions.pop(key, None)

    entry = _manual_control_sessions.get(seed)
    if entry:
        entry["expires_at"] = expires_at
        if principal:
            entry["principal"] = principal
        return entry

    session_id = _manual_session_key()
    entry = {
        "session_id": session_id,
        "expires_at": expires_at,
        "principal": principal,
    }
    _manual_control_sessions[seed] = entry
    return entry


def _resolve_manual_session(session_id: str | None) -> dict[str, Any]:
    if not operator_auth_required():
        return {"principal": "operator", "session_id": "auth-disabled"}

    token = (session_id or "").strip()
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Manual control session required")

    now = datetime.now(UTC)
    matched_entry: dict[str, Any] | None = None
    expired: list[str] = []
    for seed, entry in _manual_control_sessions.items():
        expires_at: datetime = entry.get("expires_at", now)
        if expires_at <= now:
            expired.append(seed)
            continue
        if entry.get("session_id") == token:
            matched_entry = entry
            break

    for seed in expired:
        _manual_control_sessions.pop(seed, None)

    if matched_entry is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail="Manual control session invalid or expired"
        )

    return matched_entry


def _manual_unlock_principal(request: Request, method: str) -> str:
    host = client_host(request)
    return f"{method}:{host}" if host else method


def _validate_manual_password(password: str | None) -> str:
    """The unlock password: the security settings' hash, else ``MANUAL_CONTROL_PASSWORD``, else
    the operator credential. Anything else is refused."""
    pwd = (password or "").strip()
    if not pwd:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, detail="Password required for manual unlock"
        )
    separate = os.getenv("MANUAL_CONTROL_PASSWORD")
    if separate and is_known_default_credential(separate):
        logger.warning("MANUAL_CONTROL_PASSWORD is a published default and is ignored")
        separate = None
    refusal = "Invalid password"
    if _security_settings.password_hash:
        try:
            valid = bcrypt.checkpw(
                pwd.encode("utf-8"), _security_settings.password_hash.encode("utf-8")
            )
        except ValueError as exc:
            logger.error("Invalid password hash configuration: %s", exc)
            raise HTTPException(
                status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Password configuration invalid"
            ) from exc
    elif separate:
        valid = hmac.compare_digest(pwd.encode("utf-8"), separate.encode("utf-8"))
    else:
        valid = primary_auth_service.validate_credential(pwd)
        refusal = primary_auth_service.credential_refusal() or refusal
    if not valid:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=refusal)
    return pwd


async def _limited_unlock(request: Request, check: Callable[[], Any]) -> Any:
    """Run one unlock check (in the password lane) under the login's attempt limit and
    lockout, counted against the client's address."""
    key = request_peer_key(request)
    limiter = primary_auth_service.rate_limiter
    try:
        primary_auth_service.check_attempt(key)
        try:
            result = await PASSWORDS.run(check)
        except HTTPException as exc:
            if exc.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_401_UNAUTHORIZED):
                limiter.record_failure(key)
            raise
        # Again: other attempts of this client may have failed while this one was checked.
        limiter.assert_not_locked(key)
    except AuthenticationError as exc:
        raise HTTPException(exc.status_code, detail=exc.detail, headers=exc.headers) from exc
    limiter.reset(key)
    return result


def _verify_totp_code(code: str | None) -> tuple[bool, bool]:
    config = _security_settings.totp_config
    if not config or not getattr(config, "enabled", True):
        raise HTTPException(
            status.HTTP_501_NOT_IMPLEMENTED, detail="TOTP authentication not configured"
        )
    normalized = (code or "").strip()
    if not normalized:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="TOTP code required")
    backup_codes = list(getattr(config, "backup_codes", []) or [])
    if normalized in backup_codes:
        try:
            backup_codes.remove(normalized)
            config.backup_codes = backup_codes  # type: ignore[attr-defined]
        except Exception:
            pass
        return True, True
    try:
        totp = pyotp.TOTP(config.secret, digits=config.digits, interval=config.period)
    except Exception as exc:  # pragma: no cover - misconfiguration
        logger.error("Invalid TOTP configuration: %s", exc)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Invalid TOTP configuration"
        ) from exc
    if not totp.verify(normalized, valid_window=1):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid TOTP code")
    return True, False


def _extract_bearer_token(auth_header: str | None) -> str | None:
    if not auth_header:
        return None
    scheme, _, token = auth_header.strip().partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token.strip() or None


async def _require_session(request: Request) -> UserSession:
    token = _extract_bearer_token(request.headers.get("Authorization"))
    if not token:
        raise HTTPException(status_code=401, detail="Unauthorized")
    session = await primary_auth_service.verify_token(token)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return session


async def _authorize_websocket(websocket: WebSocket) -> UserSession:
    """Authorize websocket connections.

    A bearer token (the ``Authorization`` header, or the query parameter a browser uses)
    always decides. Without one nobody is admitted while operator auth is on. With it off, a
    loopback peer (the UI server connects from one) or ``SIM_MODE`` is admitted.
    """
    # 1) Standard Bearer header
    token = _extract_bearer_token(websocket.headers.get("Authorization"))

    # 2) Query param fallbacks used by browsers that cannot set custom headers in WS
    if not token:
        try:
            qp = getattr(websocket, "query_params", None)
            if qp is not None:
                getter = getattr(qp, "get", None)
                if callable(getter):
                    token = getter("access_token") or getter("token") or getter("auth_token")
        except Exception:
            token = None

    if token:
        session = await primary_auth_service.verify_token(token)
        if not session:
            raise HTTPException(status_code=401, detail="Unauthorized")
        return session

    if operator_auth_required():
        raise HTTPException(status_code=401, detail="Unauthorized")

    # 3) Auth off: local development (loopback) and SIM_MODE
    client = websocket.client
    if client is not None:
        host = (
            client[0] if isinstance(client, (list, tuple)) else getattr(client, "host", None)
        ) or ""
    else:
        host = websocket.headers.get("host", "")
    host_lower = str(host).lower()
    if (
        host_lower.startswith("127.")
        or host_lower in {"::1", "localhost", "testserver", "testclient"}
        or is_simulation_mode()
    ):
        session = UserSession.create_operator_session(
            client_ip=host_lower or None, user_agent=websocket.headers.get("User-Agent")
        )
        return session

    raise HTTPException(status_code=401, detail="Unauthorized")


# Endpoints


@router.post("/auth/login", response_model=AuthResponse)
async def auth_login(payload: AuthLoginRequest, request: Request):
    credential = payload.credential
    if credential is None and payload.username is not None and payload.password is not None:
        credential = payload.password if payload.username == "admin" else ""

    try:
        result = await primary_auth_service.authenticate(
            credential or "",
            client_identifier=request_peer_key(request),
            client_ip=client_host(request),
            user_agent=request.headers.get("User-Agent"),
        )
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.detail, headers=exc.headers
        ) from exc  # noqa: E501

    session = result.session
    user = UserOut(
        id=session.user_id,
        username=session.username,
        role=session.security_context.role.value,
        created_at=session.created_at,
    )
    expires_in = max(0, int((result.expires_at - datetime.now(UTC)).total_seconds()))

    return AuthResponse(
        access_token=result.token,
        token=result.token,
        expires_in=expires_in,
        expires_at=result.expires_at,
        user=user,
    )


@router.post("/auth/refresh", response_model=RefreshResponse)
async def auth_refresh(request: Request):
    session = await _require_session(request)
    result = primary_auth_service.refresh_session_token(session)
    expires_in = max(0, int((result.expires_at - datetime.now(UTC)).total_seconds()))
    return RefreshResponse(
        access_token=result.token,
        token=result.token,
        expires_in=expires_in,
        expires_at=result.expires_at,
    )


@router.post("/auth/logout")
async def auth_logout(request: Request):
    session = await _require_session(request)
    await primary_auth_service.terminate_session(session.session_id, "user_logout")
    return {"ok": True}


@router.get("/auth/profile", response_model=UserOut)
async def auth_profile(request: Request):
    session = await _require_session(request)
    return UserOut(
        id=session.user_id,
        username=session.username,
        role=session.security_context.role.value,
        created_at=session.created_at,
    )


@router.get("/control/manual-unlock/status", response_model=ManualUnlockStatusResponse)
async def manual_unlock_status():
    if not operator_auth_required():
        timeout_minutes = getattr(_security_settings, "session_timeout_minutes", 60)
        expires_at = _manual_session_expiry(timeout_minutes)
        session_entry = _store_manual_session("auth-disabled", expires_at, "operator")
        return ManualUnlockStatusResponse(
            authorized=True,
            session_id=session_entry["session_id"],
            expires_at=session_entry["expires_at"].isoformat(),
            principal=session_entry.get("principal"),
        )
    # Only POST /control/manual-unlock, with the password, grants a session.
    return ManualUnlockStatusResponse(authorized=False, reason="manual_unlock_required")


@router.post("/control/manual-unlock", response_model=ManualUnlockResponse)
async def manual_unlock(request: Request, body: ManualUnlockRequest):
    if not operator_auth_required():
        timeout_minutes = getattr(_security_settings, "session_timeout_minutes", 60)
        expires_at = _manual_session_expiry(timeout_minutes)
        session_entry = _store_manual_session("auth-disabled", expires_at, "operator")
        return ManualUnlockResponse(
            authorized=True,
            session_id=session_entry["session_id"],
            expires_at=session_entry["expires_at"].isoformat(),
            principal=session_entry.get("principal"),
            source="auth_disabled",
        )

    method = (body.method or "").strip().lower()
    security_level = await store.run(get_security_level)
    if not method:
        if security_level == SecurityLevel.TUNNEL_AUTH:
            method = "cloudflare"
        elif security_level == SecurityLevel.GOOGLE_OAUTH:
            method = "google"
        elif security_level == SecurityLevel.TOTP:
            method = "totp"
        else:
            method = "password"
    if method in {"cloudflare", "cloudflare_tunnel_auth", "tunnel"}:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Cloudflare Access unlock is not implemented: the backend cannot verify the "
            "Access token. Unlock with the password.",
        )

    if method in {"password", "password_only"}:
        password = await _limited_unlock(request, lambda: _validate_manual_password(body.password))
        principal = _manual_unlock_principal(request, "password")
        timeout_minutes = getattr(_security_settings, "session_timeout_minutes", 60)
        expires_at = _manual_session_expiry(timeout_minutes)
        seed_material = f"password:{principal}:{password}"
        seed = f"password:{hashlib.sha256(seed_material.encode('utf-8')).hexdigest()}"
        session_entry = _store_manual_session(seed, expires_at, principal)
        logger.info("manual_control.unlock", extra={"method": "password", "principal": principal})
        return ManualUnlockResponse(
            authorized=True,
            session_id=session_entry["session_id"],
            expires_at=session_entry["expires_at"].isoformat(),
            principal=principal,
            source="password",
        )

    if method in {"totp", "password_totp"}:
        (totp_ok, backup_used), password = await _limited_unlock(
            request,
            lambda: (_verify_totp_code(body.totp_code), _validate_manual_password(body.password)),
        )
        principal = _manual_unlock_principal(request, "totp")
        timeout_minutes = getattr(_security_settings, "session_timeout_minutes", 60)
        expires_at = _manual_session_expiry(timeout_minutes)
        seed_material = f"totp:{principal}:{body.totp_code or ''}:{password}:{'backup' if backup_used else 'primary'}"  # noqa: E501
        seed = f"totp:{hashlib.sha256(seed_material.encode('utf-8')).hexdigest()}"
        session_entry = _store_manual_session(seed, expires_at, principal)
        logger.info(
            "manual_control.unlock",
            extra={
                "method": "totp",
                "principal": principal,
                "backup_used": backup_used,
                "verified": totp_ok,
            },
        )
        return ManualUnlockResponse(
            authorized=True,
            session_id=session_entry["session_id"],
            expires_at=session_entry["expires_at"].isoformat(),
            principal=principal,
            source="totp_backup" if backup_used else "totp",
        )

    if method in {"google", "google_auth"}:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Google-based manual unlock is not implemented",
        )

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unknown manual unlock method",
    )
