from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..safety.estop_handler import EstopClearRefused, estop_active
from ..safety.estop_handler import clear_emergency_stop as _clear_shared_latch

router = APIRouter()


class EmergencyClearRequest(BaseModel):
    confirmation: bool = Field(False, description="Operator confirmation required to clear E-stop")
    reason: str | None = Field(default=None, description="Optional reason or operator note")


@router.post("/control/emergency_clear")
async def clear_emergency_stop(payload: EmergencyClearRequest):
    """Clear emergency stop after explicit operator confirmation.

    Behavior:
    - Requires payload.confirmation == True, otherwise 422
    - If E-stop not active, returns 200 idempotently
    - Clears the one shared E-stop latch (tractor view included); the tractor
      stays de-authorized and the blade stays off
    - 409 while a stop-class interlock (tilt, obstacle) is still active
    """
    # Enforce explicit confirmation
    if not payload.confirmation:
        raise HTTPException(status_code=422, detail="Confirmation required to clear emergency stop")

    # If already clear, respond idempotently
    if not estop_active():
        return {"status": "EMERGENCY_CLEARED", "idempotent": True}

    # Clear the shared latch
    try:
        await _clear_shared_latch()
    except EstopClearRefused as exc:
        raise HTTPException(
            status_code=409, detail=f"Cannot clear: interlock still active ({exc})"
        ) from exc
    # Minimal response aligned with integration tests
    return {
        "status": "EMERGENCY_CLEARED",
        "timestamp": datetime.now(UTC).isoformat(),
    }
