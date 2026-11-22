from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..safety.estop_handler import clear_emergency_stop as _clear_shared_latch
from ..safety.estop_handler import estop_active

# Reuse blade state used by existing v2 control endpoints
from .rest import _blade_state  # minimal coupling to keep behavior consistent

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
    - Clears the one shared E-stop latch (tractor view included), keeps blade off
    - Attempts to clear emergency on RoboHAT if connected
    """
    # Enforce explicit confirmation
    if not payload.confirmation:
        raise HTTPException(status_code=422, detail="Confirmation required to clear emergency stop")

    # If already clear, respond idempotently
    if not estop_active():
        return {"status": "EMERGENCY_CLEARED", "idempotent": True}

    # Clear the shared latch (also informs RoboHAT) and ensure blade remains off
    await _clear_shared_latch()
    _blade_state["active"] = False

    # Minimal response aligned with integration tests
    return {
        "status": "EMERGENCY_CLEARED",
        "timestamp": datetime.now(UTC).isoformat(),
    }
