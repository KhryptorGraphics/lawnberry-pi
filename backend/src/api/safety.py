"""Safety API: clears a latched emergency stop via /control/emergency_clear, with audit logging and
a blade-hold check.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..core.persistence import persistence
from ..safety.estop_handler import EstopClearRefused, estop_active
from ..safety.estop_handler import clear_emergency_stop as _clear_shared_latch
from .deps import require_operator_auth

router = APIRouter()
logger = logging.getLogger(__name__)


class EmergencyClearRequest(BaseModel):
    confirmation: bool = Field(False, description="Operator confirmation required to clear E-stop")
    reason: str | None = Field(
        default=None, max_length=500, description="Optional reason or operator note"
    )


def _peer(request: Request) -> str | None:
    """The connection's peer address; never ``X-Client-Id``, which the caller writes."""
    try:
        return request.client.host if request.client else None
    except Exception:
        return None


def _audit_clear(request: Request, reason: str | None, outcome: str, **details: Any) -> None:
    """Record a clear (or a refused one) with its reason and who sent it (SEC-11, SEC3-08).

    A failing audit store must not strand the operator.
    """
    try:
        persistence.add_audit_log(
            "control.emergency_clear",
            client_id=_peer(request),
            resource="emergency_stop",
            details={"reason": reason, "outcome": outcome, **details},
        )
    except Exception:
        logger.exception("E-stop clear audit row could not be written")


def _blade_hold() -> str | None:
    try:
        from ..services.tractor_service import get_tractor_service

        return get_tractor_service().blade_hold
    except Exception:
        logger.exception("Tractor blade hold unreadable")
        return "tractor state unreadable"


@router.post("/control/emergency_clear", dependencies=[Depends(require_operator_auth)])
async def clear_emergency_stop(payload: EmergencyClearRequest, request: Request):
    """Clear emergency stop after explicit operator confirmation.

    Behavior:
    - Requires payload.confirmation == True, otherwise 422
    - If E-stop not active and nothing is held, returns 200 idempotently
    - Clears the one shared E-stop latch (tractor view included); the tractor
      stays de-authorized and the blade stays off
    - 409 while a stop-class interlock (tilt, obstacle) is still active or a stop
      is still driving the outputs
    - ``blade_hold`` names what the clear did not release (a tilt reading the
      monitor could not vouch for); every clear and refusal is audited with its
      reason and the caller's peer address
    """
    # Enforce explicit confirmation
    if not payload.confirmation:
        raise HTTPException(status_code=422, detail="Confirmation required to clear emergency stop")

    # If already clear, respond idempotently (a held blade still needs the clear)
    if not estop_active() and _blade_hold() is None:
        _audit_clear(request, payload.reason, "idempotent")
        return {"status": "EMERGENCY_CLEARED", "idempotent": True, "blade_hold": None}

    peer = _peer(request)
    try:
        result = await _clear_shared_latch(
            cleared_by=f"api:/control/emergency_clear ({peer or 'unknown peer'})",
            note=payload.reason,
        )
    except EstopClearRefused as exc:
        _audit_clear(request, payload.reason, "refused", refused_because=str(exc))
        raise HTTPException(
            status_code=409, detail=f"Cannot clear: interlock still active ({exc})"
        ) from exc
    hold = result.get("blade_hold")
    _audit_clear(request, payload.reason, "cleared", blade_hold=hold)
    # Minimal response aligned with integration tests
    return {
        "status": "EMERGENCY_CLEARED",
        "timestamp": datetime.now(UTC).isoformat(),
        "blade_hold": hold,
    }
