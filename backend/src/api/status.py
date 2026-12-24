"""Status API exposing robot state over REST and WebSocket.

Implements T024 minimal contract: GET /api/v2/status returns current state
and a WebSocket at /api/v2/ws/status streams updates at ~5Hz.
"""

from __future__ import annotations
# ruff: noqa: I001

import asyncio
import datetime
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from ..core.robot_state_manager import get_robot_state_manager
from ..core.ws_policy import SEND_TIMEOUT_S, ws_registry
from ..models.safety_interlock import InterlockState
from ..safety.estop_handler import estop_active
from ..services.auth_service import operator_auth_required, primary_auth_service
from ..services.websocket_hub import _motor_status, websocket_hub
from .routers.telemetry import admit_bounded_websocket


router = APIRouter()


class SafetyStatus(BaseModel):
    """The safety block of every status route. None: nothing measures it."""

    emergency_stop_active: bool = False
    tilt_detected: bool | None = None
    obstacle_detected: bool | None = None
    blade_safety_ok: bool | None = None
    safety_interlocks: list[str] = []


def robot_status() -> dict[str, Any]:
    """Navigation, safety and motor state for every status route (audit SAF-13).

    A latch and an active interlock are always reported. What nothing measures is None, never a
    value that reads as safe: the tilt without a fresh IMU reading, obstacles while a ToF sensor
    delivers nothing, and whether the blade is safe with the platform disabled or the tilt unread.
    """
    from ..safety.obstacle_stop import get_obstacle_guard
    from ..services.tractor_service import get_tractor_service

    st = get_robot_state_manager().get_state()
    active = {
        i.interlock_type.value
        for i in st.active_interlocks
        if getattr(i, "state", None) == InterlockState.ACTIVE
    }
    latched = estop_active()
    tractor = get_tractor_service()

    def tripped(interlock: str, measured: bool) -> bool | None:
        return True if interlock in active else False if measured else None

    tilt = tripped("tilt_detected", tractor.tilt_status().tilt_protection_active)
    obstacle = tripped("obstacle_detected", not get_obstacle_guard().assess().faults)
    # True when nothing in the safety chain forbids engaging the blade
    if latched or active:
        blade_ok = False
    else:
        blade_ok = True if tractor.enabled and tilt is False else None
    return {
        "navigation_state": str(st.navigation_mode),
        "safety_status": {
            "emergency_stop_active": latched,
            "tilt_detected": tilt,
            "obstacle_detected": obstacle,
            "blade_safety_ok": blade_ok,
            "safety_interlocks": [
                (i.interlock_type.value if hasattr(i, "interlock_type") else str(i))
                for i in st.active_interlocks
            ],
        },
        "motor_status": _motor_status(),
    }


@router.get("/api/v2/status")
async def get_status_v2():
    """Return current robot state in a simplified schema for contract tests."""
    st = get_robot_state_manager().get_state()
    return {
        "battery_percentage": st.battery.percentage,
        **robot_status(),
        "last_updated": st.last_updated.isoformat(),
    }


@router.websocket("/api/v2/ws/status")
async def ws_status(websocket: WebSocket):
    """Stream robot state at approximately 5Hz.

    Admitted through ``admit_bounded_websocket`` like the telemetry socket (handshake
    and connection budgets), with a token while operator auth is on and without one while it
    is off; with one, it ends when its login does. A client that stops reading is dropped after
    ``SEND_TIMEOUT_S`` instead of holding its slot open.
    """
    session, slot = await admit_bounded_websocket(websocket, authorize=operator_auth_required())
    cadence_hz = 5.0
    mgr = get_robot_state_manager()
    try:
        await websocket.accept()
        while True:
            if session is not None and not primary_auth_service.is_live(session):
                await websocket.close(code=1008)  # logged out or expired
                return
            # Update state opportunistically from the same telemetry source used for dashboard
            telemetry: dict[str, Any] = await websocket_hub.current_telemetry()
            mgr.update_from_telemetry(telemetry)
            st = mgr.get_state()
            async with asyncio.timeout(SEND_TIMEOUT_S):
                await websocket.send_json(
                    {
                        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                        "battery_percentage": st.battery.percentage,
                        "navigation_state": str(st.navigation_mode),
                        "position": st.position.model_dump(),
                    }
                )
            await asyncio.sleep(1.0 / cadence_hz)
    except (WebSocketDisconnect, TimeoutError):
        return
    finally:
        ws_registry.release(slot)
