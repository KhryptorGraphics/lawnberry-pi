"""Zero-turn mower control endpoints (v2).

Operate the mower's actuators (left/right drive lever, throttle, blade PTO,
starter) with the standard safety interlocks enforced by
``TractorControlService``. Writes require operator auth and are refused with
503 while ``enabled: false`` in config/tractor.yaml; the emergency stop and
state read are always available.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ...models.tractor_control import TractorCommand
from ...safety.estop_handler import clear_emergency_stop, trigger_emergency_stop
from ...services.tractor_service import get_tractor_service
from ..deps import require_operator_auth

router = APIRouter()


def require_tractor_enabled() -> None:
    """Refuse commands while the platform is disabled in config/tractor.yaml."""
    if not get_tractor_service().enabled:
        raise HTTPException(
            status_code=503,
            detail="Tractor platform is disabled in config/tractor.yaml (enabled: false)",
        )


# Every state-changing route except the E-stop.
_COMMAND = [Depends(require_tractor_enabled), Depends(require_operator_auth)]


class ValueBody(BaseModel):
    value: float = Field(..., ge=-1.0, le=1.0)


class BladeBody(BaseModel):
    engaged: bool


@router.get("/tractor/state")
async def tractor_state() -> dict[str, Any]:
    return get_tractor_service().get_state().model_dump(mode="json")


@router.post("/tractor/left-lever", dependencies=_COMMAND)
async def tractor_left_lever(body: ValueBody) -> dict[str, Any]:
    return await get_tractor_service().set_left_lever(body.value)


@router.post("/tractor/right-lever", dependencies=_COMMAND)
async def tractor_right_lever(body: ValueBody) -> dict[str, Any]:
    return await get_tractor_service().set_right_lever(body.value)


@router.post("/tractor/throttle", dependencies=_COMMAND)
async def tractor_throttle(body: ValueBody) -> dict[str, Any]:
    return await get_tractor_service().set_throttle(body.value)


@router.post("/tractor/blade", dependencies=_COMMAND)
async def tractor_blade(body: BladeBody) -> dict[str, Any]:
    return await get_tractor_service().engage_blade(body.engaged)


@router.post("/tractor/starter", dependencies=_COMMAND)
async def tractor_starter() -> dict[str, Any]:
    """Run the engine-start sequence (interlock-gated)."""
    return await get_tractor_service().start_engine()


@router.post("/tractor/stop-engine", dependencies=_COMMAND)
async def tractor_stop_engine() -> dict[str, Any]:
    return await get_tractor_service().stop_engine()


@router.post("/tractor/command", dependencies=_COMMAND)
async def tractor_command(command: TractorCommand) -> dict[str, Any]:
    """Apply a full actuation command, honoring interlocks."""
    return await get_tractor_service().apply(command)


@router.post("/tractor/authorize", dependencies=_COMMAND)
async def tractor_authorize() -> dict[str, Any]:
    get_tractor_service().authorize()
    return {"status": "authorized"}


@router.post("/tractor/revoke", dependencies=_COMMAND)
async def tractor_revoke() -> dict[str, Any]:
    get_tractor_service().revoke()
    return {"status": "revoked"}


@router.post("/tractor/emergency-stop")
async def tractor_emergency_stop() -> dict[str, Any]:
    """Disengage the blade and center/idle the drive immediately (always available).

    Latches the shared E-stop, so the legacy drive/blade routes refuse too.
    """
    await trigger_emergency_stop("tractor_api")
    return {"status": "emergency_stop", "engine": get_tractor_service().state.engine.value}


@router.post("/tractor/clear-emergency", dependencies=_COMMAND)
async def tractor_clear_emergency() -> dict[str, Any]:
    await clear_emergency_stop()
    return {"status": "ok"}
