"""Controller status (v2): the two controllers, their heartbeat, and INA3221 channel detail.

``GET /controllers`` returns the same payload the ``telemetry.controllers``
WebSocket topic carries. ``POST /controllers/rearm`` clears the failover
latch and nothing else. Nothing here commands an output; see
``services/controller_link_service.py``.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ...core.simulation import is_simulation_mode
from ...drivers.sensors.ina3221_driver import BATTERY_CHANNEL
from ...models.controller_link import (
    ControllersStatus,
    FailoverState,
    PeerStatus,
    PowerChannel,
    PowerChannels,
)
from ...models.sensor_data import SensorStatus
from ...services.controller_link_service import get_controller_link_service
from ...services.websocket_hub import websocket_hub
from ..deps import require_operator_auth

router = APIRouter()


@router.get("/controllers", response_model=ControllersStatus)
async def controllers_status() -> ControllersStatus:
    """Local controller, peer, heartbeat, failover state, multiplexer, relays, HaLow."""
    return get_controller_link_service().status()


class RearmBody(BaseModel):
    operator_confirmed: bool


@router.post(
    "/controllers/rearm",
    response_model=ControllersStatus,
    dependencies=[Depends(require_operator_auth)],
)
async def controllers_rearm(body: RearmBody) -> ControllersStatus:
    """Clear the failover latch after a deliberate operator confirmation.

    It moves nothing on the machine and lifts the refusal to authorise. 409 while the peer
    is still lost (or the heartbeat is not configured); 200 with the current status
    when there is nothing latched.
    """
    if not body.operator_confirmed:
        raise HTTPException(status_code=400, detail="operator_confirmed must be true")
    service = get_controller_link_service()
    status = service.status()
    if status.peer.status is PeerStatus.NOT_CONFIGURED:
        raise HTTPException(status_code=409, detail="The controller heartbeat is not configured.")
    if status.failover.state is not FailoverState.FAULT_LATCHED:
        return status  # nothing to clear
    if not service.rearm(operator_confirmed=True):
        raise HTTPException(
            status_code=409,
            detail=(
                "Cannot re-arm: the peer controller is still lost or does not hear this one. "
                + (status.peer.detail or "")
            ).strip(),
        )
    return service.status()


def power_channels(manager: Any | None, simulated: bool) -> PowerChannels:
    """Per-channel INA3221 view built from the sensor manager's last power reading.

    Reads nothing from the bus. Channels other than the battery channel are
    wired to nothing and are reported as unused, without values.
    """
    power = getattr(manager, "power", None)
    reading = getattr(power, "last_reading", None)
    read_ts = getattr(getattr(power, "_ina_driver", None), "_last_read_ts", None)
    if power is None:
        state, detail = "unavailable", "The sensor manager has not been started."
    elif getattr(power, "status", None) != SensorStatus.ONLINE:
        state, detail = "unavailable", "The INA3221 is not online."
    elif reading is None or read_ts is None:
        state, detail = "unavailable", "No power reading has been taken yet."
    elif getattr(reading, "stale", False):
        state = "unavailable"
        detail = (
            f"The last INA3221 read failed; the last good reading is "
            f"{time.time() - read_ts:.0f} s old."
        )
    elif reading.battery_voltage is None:
        state = "unavailable"
        detail = "The INA3221 answers but measures no battery voltage: check the lead on channel 3."
    else:
        state, detail = ("simulated" if simulated else "real"), None
    live = state != "unavailable"
    channels = [
        PowerChannel(
            channel=ch,
            role="battery" if ch == BATTERY_CHANNEL else "unused",
            state=state if ch == BATTERY_CHANNEL else "unused",
            voltage_v=reading.battery_voltage if live and ch == BATTERY_CHANNEL else None,
            current_a=reading.battery_current if live and ch == BATTERY_CHANNEL else None,
            power_w=reading.battery_power if live and ch == BATTERY_CHANNEL else None,
            age_s=round(time.time() - read_ts, 3) if live and ch == BATTERY_CHANNEL else None,
            detail=detail if ch == BATTERY_CHANNEL else "Nothing is wired to this channel.",
        )
        for ch in (1, 2, 3)
    ]
    return PowerChannels(
        timestamp=datetime.now(UTC), sensor="ina3221", simulated=simulated, channels=channels
    )


@router.get("/power/channels", response_model=PowerChannels)
async def power_channel_detail() -> PowerChannels:
    """INA3221 readings per channel (battery is channel 3): real, simulated or unavailable."""
    return power_channels(websocket_hub._sensor_manager, is_simulation_mode())
