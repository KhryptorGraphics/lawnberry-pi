"""Zero-turn mower control endpoints (v2).

Operate the mower's actuators (left/right drive lever, throttle, blade PTO,
starter) with the standard safety interlocks enforced by
``TractorControlService``. Writes require operator auth and are refused with
503 while ``enabled: false`` in config/tractor.yaml. The safe-direction
commands (emergency stop, revoke, stop-engine, starter stop) and the state
read are always accepted.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ...core.persistence import persistence
from ...models.tractor_control import LEVER_NEUTRAL_EPS, TractorCommand
from ...safety.estop_handler import (
    EstopClearRefused,
    clear_emergency_stop,
    estop_active,
    stop_failure_detail,
    trigger_emergency_stop,
)
from ...services.auth_service import primary_auth_service
from ...services.tractor_attestation import (
    ATTESTATION_VALID_S,
    ATTESTATION_WORDING_VERSION,
    DISTANCE_NOT_SET_DETAIL,
    AttestationRefused,
    attestation_sentence,
)
from ...services.tractor_service import THROTTLE_IDLE_EPS, get_tractor_service
from ..deps import require_operator_auth

router = APIRouter()
logger = logging.getLogger(__name__)


def require_tractor_enabled() -> None:
    """Refuse commands while the platform is disabled in config/tractor.yaml."""
    refusal = get_tractor_service().platform_blocker()  # the "platform_enabled" interlock
    if refusal:
        raise HTTPException(status_code=503, detail=refusal)


# Every state-changing route except the safe-direction ones.
_COMMAND = [Depends(require_tractor_enabled), Depends(require_operator_auth)]
# Routes whose command may be in the safe direction: the handler checks the platform.
_MAYBE_SAFE = [Depends(require_operator_auth)]


def _require_enabled_unless(safe: bool) -> None:
    """A safe-direction command (neutral, idle, blade off) is accepted on a disabled
    platform too, as long as the outputs were initialised; anything else needs it enabled."""
    svc = get_tractor_service()
    if not (safe and (svc.enabled or svc.initialized)):
        require_tractor_enabled()


def _neutral(value: float) -> bool:
    return abs(value) <= LEVER_NEUTRAL_EPS


class ValueBody(BaseModel):
    value: float = Field(..., ge=-1.0, le=1.0)
    # How long the command stays in force without a refresh (the command deadman;
    # clamped to config/tractor.yaml command_deadman.max_hold_ms; default default_hold_ms).
    duration_ms: int | None = Field(None, ge=1, le=60_000)


class BladeBody(BaseModel):
    engaged: bool


class CrankBody(BaseModel):
    crank_id: int | None = None


def _not_confirmed(result: dict[str, Any], what: str) -> dict[str, Any]:
    """500 with the outputs named when a neutral / stop was not confirmed; else the result."""
    if result.get("status") == "partial":
        failed = ", ".join(result.get("failed") or ["unknown"])
        raise HTTPException(
            status_code=500,
            detail=f"{what}, but not confirmed for: {failed}. Neutral is being re-asserted; "
            "treat the mower as still live and stop it at the machine.",
        )
    return result


@router.get("/tractor/state")
async def tractor_state() -> dict[str, Any]:
    svc = get_tractor_service()
    state = svc.get_state().model_dump(mode="json")
    # True while a stop could not confirm every output (see the "stop_confirmed" interlock).
    state["stop_unconfirmed"] = svc.stop_unconfirmed
    state["stop_unconfirmed_for"] = sorted(svc._unconfirmed)
    return state


@router.post("/tractor/left-lever", dependencies=_MAYBE_SAFE)
async def tractor_left_lever(body: ValueBody) -> dict[str, Any]:
    _require_enabled_unless(_neutral(body.value))
    return _not_confirmed(
        await get_tractor_service().set_left_lever(body.value, duration_ms=body.duration_ms),
        "Neutral requested",
    )


@router.post("/tractor/right-lever", dependencies=_MAYBE_SAFE)
async def tractor_right_lever(body: ValueBody) -> dict[str, Any]:
    _require_enabled_unless(_neutral(body.value))
    return _not_confirmed(
        await get_tractor_service().set_right_lever(body.value, duration_ms=body.duration_ms),
        "Neutral requested",
    )


@router.post("/tractor/throttle", dependencies=_MAYBE_SAFE)
async def tractor_throttle(body: ValueBody) -> dict[str, Any]:
    _require_enabled_unless(body.value <= THROTTLE_IDLE_EPS)
    return await get_tractor_service().set_throttle(body.value, duration_ms=body.duration_ms)


@router.post("/tractor/blade", dependencies=_MAYBE_SAFE)
async def tractor_blade(body: BladeBody) -> dict[str, Any]:
    _require_enabled_unless(not body.engaged)
    return await get_tractor_service().engage_blade(body.engaged)


@router.post("/tractor/starter/start", dependencies=_COMMAND)
async def tractor_starter_start() -> dict[str, Any]:
    """Begin cranking (interlock-gated). The relay stays on only while
    ``/tractor/starter/keepalive`` keeps arriving, up to the maximum crank time."""
    return await get_tractor_service().start_crank()


@router.post("/tractor/starter/keepalive", dependencies=_COMMAND)
async def tractor_starter_keepalive(body: CrankBody | None = None) -> dict[str, Any]:
    """Re-assert the hold (send about every 250 ms). Never energizes the relay."""
    return get_tractor_service().keepalive_crank(body.crank_id if body else None)


@router.post("/tractor/starter/stop")
async def tractor_starter_stop() -> dict[str, Any]:
    """Release the starter. Safe direction: always accepted."""
    return get_tractor_service().stop_crank()


@router.post("/tractor/stop-engine")
async def tractor_stop_engine() -> dict[str, Any]:
    """Safe direction: always accepted, also on a disabled platform.

    There is no engine-kill output: this drops the starter and the blade and
    sets the software engine mark to off (``engine_kill_output: false``).
    Answers 500 (naming the outputs) when the safe stop was not confirmed.
    """
    return _not_confirmed(await get_tractor_service().stop_engine(), "Engine marked off")


@router.post("/tractor/command", dependencies=_MAYBE_SAFE)
async def tractor_command(command: TractorCommand) -> dict[str, Any]:
    """Apply a full actuation command, honoring interlocks."""
    _require_enabled_unless(
        _neutral(command.left_lever)
        and _neutral(command.right_lever)
        and command.throttle <= THROTTLE_IDLE_EPS
        and not command.blade_engaged
    )
    return await get_tractor_service().apply(command)


@router.post("/tractor/authorize", dependencies=_COMMAND)
async def tractor_authorize() -> dict[str, Any]:
    """Refused (409, with the reason) while the E-stop is latched or a stop interlock is active."""
    result = get_tractor_service().authorize()
    if result["status"] != "ok":
        raise HTTPException(status_code=409, detail=f"Cannot authorise: {result['reason']}")
    return {"status": "authorized"}


@router.post("/tractor/revoke")
async def tractor_revoke() -> dict[str, Any]:
    """Safe direction: always accepted, also on a disabled platform.

    Also the safe stop (levers neutral, PTO off, throttle idle) and a
    synchronous pause of whatever was driving: authorisation gates motion.
    Answers 500 (authorisation is revoked all the same) when a write could
    not be confirmed.
    """
    failed = await get_tractor_service().revoke_and_stop()
    if failed:
        raise HTTPException(
            status_code=500,
            detail=f"Authorisation revoked, but neutral not confirmed for: {', '.join(failed)}. "
            "Treat the mower as still moving and stop it at the machine.",
        )
    return {"status": "revoked"}


@router.post("/tractor/emergency-stop")
async def tractor_emergency_stop(request: Request) -> dict[str, Any]:
    """Disengage the blade and center/idle the drive immediately (always available).

    Latches the shared E-stop, so the legacy drive/blade routes refuse too.
    Answers 500 (latch set, ``detail`` names the actuators) when a relay or
    servo write could not be confirmed, so the dashboard never shows a stop
    that did not fully happen as done. No body is read (none is needed), and
    the audit row names the connection's peer address: the route is open, so
    that address is the only record of who stopped the mower.
    """
    result = await trigger_emergency_stop("tractor_api")
    detail = stop_failure_detail(result)
    reply = {"status": "emergency_stop", "engine": get_tractor_service().state.engine.value}
    _audit_stop(request, {"response": reply if not detail else {"detail": detail, **result}})
    if detail:
        raise HTTPException(status_code=500, detail=detail)
    return reply


def _peer(request: Request) -> str | None:
    """The connection's peer address (never a client-written header); never raises."""
    try:
        return request.client.host if request.client else None
    except Exception:
        return None


def _audit_stop(request: Request, details: dict[str, Any]) -> None:
    """A failing audit store never changes a stop's response."""
    try:
        persistence.add_audit_log(
            "tractor.emergency_stop",
            client_id=_peer(request),
            resource="tractor_emergency_stop",
            details=details,
        )
    except Exception:
        logger.exception("Tractor E-stop audit row could not be written")


@router.post("/tractor/clear-emergency", dependencies=_COMMAND)
async def tractor_clear_emergency(request: Request) -> dict[str, Any]:
    """Clear the shared E-stop (the tractor stays de-authorised).

    409 while a stop-class interlock is active or a stop is still driving the
    outputs. ``blade_hold`` names what the clear did not release. Audited with
    the caller's peer address, refusals included.
    """
    peer = _peer(request)
    try:
        result = await clear_emergency_stop(cleared_by=f"api:/tractor/clear-emergency ({peer})")
    except EstopClearRefused as exc:
        _audit_clear(request, "refused", refused_because=str(exc))
        raise HTTPException(
            status_code=409, detail=f"Cannot clear: interlock still active ({exc})"
        ) from exc
    hold = result.get("blade_hold")
    _audit_clear(request, "cleared", blade_hold=hold)
    return {"status": "ok", "blade_hold": hold}


def _audit_clear(request: Request, outcome: str, **details: Any) -> None:
    try:
        persistence.add_audit_log(
            "tractor.clear_emergency",
            client_id=_peer(request),
            resource="emergency_stop",
            details={"outcome": outcome, **details},
        )
    except Exception:
        logger.exception("Tractor E-stop clear audit row could not be written")


# --- Operator attestation (owner ruling R17, decision brief D-05) ---------------------------


class AttestBody(BaseModel):
    # The sentence exactly as GET /tractor/attest served it: the text the operator confirmed.
    sentence: str = Field(..., max_length=1000)
    # The clear distance the operator typed: it must be the N in that sentence.
    distance_m: float = Field(..., allow_inf_nan=False)


def _cannot_attest() -> str | None:
    """Why no attestation can be given now; None when one can."""
    svc = get_tractor_service()
    platform = svc.platform_blocker()
    if platform:
        return platform
    if svc.attestation_distance_m is None:
        return DISTANCE_NOT_SET_DETAIL
    if estop_active():
        return "emergency stop active: clear it, then attest"
    return None


@router.get("/tractor/attest")
async def tractor_attestation() -> dict[str, Any]:
    """The sentence the operator confirms, with its clear distance, and the attestation in force.

    ``sentence`` is null while ``config/limits.yaml`` ``attestation_clear_distance_m`` is null
    (the owner has not given N): ``cannot_attest`` then says so. The client shows the sentence
    as served and posts it back unchanged; it never carries a copy of the wording.
    """
    svc = get_tractor_service()
    view = svc.attestation_view()
    return {
        "sentence": attestation_sentence(svc.attestation_distance_m),
        "wording_version": ATTESTATION_WORDING_VERSION,
        "required_distance_m": svc.attestation_distance_m,
        "valid_for_s": ATTESTATION_VALID_S,
        "cannot_attest": _cannot_attest(),
        "armed": view.armed,
        "attested": view.valid,
        "attestation_expires_in_s": view.expires_in_s,
        "attestation_distance_m": view.distance_m,
        "attestation_in_use_by": view.in_use_by,
        "detail": view.detail,
    }


@router.post("/tractor/attest", dependencies=_MAYBE_SAFE)
async def tractor_attest(body: AttestBody, request: Request) -> dict[str, Any]:
    """The operator attests the area clear: good for one blade engagement or one autonomous start.

    503 while the platform is disabled; 409 with the reason while the clear distance is not set
    (``attestation distance not set``), the E-stop is latched, the sentence is not the current
    wording, or the distance is not the one in it. Every answer, accepted or refused, is written
    to the audit log with the caller's peer address (and the signed-in user, when there is
    one); an attestation whose row cannot be written is not accepted (503).
    """
    svc = get_tractor_service()
    client, user = _peer(request), await _session_user(request)
    asked = {
        "distance_m": body.distance_m,
        "required_distance_m": svc.attestation_distance_m,
        "wording_version": ATTESTATION_WORDING_VERSION,
        "user": user,
        "at": datetime.now(UTC).isoformat(),
    }
    platform = svc.platform_blocker()
    if platform:
        _audit_attest(client, "refused", reason=platform, **asked)
        raise HTTPException(status_code=503, detail=platform)
    try:
        attestation = svc.attest(body.sentence, body.distance_m, client=client, user=user)
    except AttestationRefused as exc:
        _audit_attest(client, "refused", reason=str(exc), **asked)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not _audit_attest(client, "accepted", **attestation.audit()):
        svc.void_attestation("its audit row could not be written")
        raise HTTPException(
            status_code=503,
            detail="Attestation not accepted: the audit log could not be written.",
        )
    return {
        "status": "attested",
        "attestation_id": attestation.id,
        "distance_m": attestation.distance_m,
        "wording_version": attestation.wording_version,
        "expires_in_s": ATTESTATION_VALID_S,
        "detail": svc.attestation_view().detail,
    }


async def _session_user(request: Request) -> str | None:
    """The signed-in operator when a valid bearer token came with the request; never raises.

    Authentication is off on the mower (R3): the peer address is then the only record of who.
    """
    header = request.headers.get("Authorization") or ""
    if not header.lower().startswith("bearer "):
        return None
    try:
        session = await primary_auth_service.verify_token(header.split(" ", 1)[1].strip())
    except Exception:
        return None
    return getattr(session, "username", None) if session else None


def _audit_attest(client: str | None, outcome: str, **details: Any) -> bool:
    """One ``tractor.attest`` row; False when it could not be written."""
    try:
        persistence.add_audit_log(
            "tractor.attest",
            client_id=client,
            resource="tractor_attestation",
            details={"outcome": outcome, **details},
        )
        return True
    except Exception:
        logger.exception("Tractor attestation audit row could not be written")
        return False
