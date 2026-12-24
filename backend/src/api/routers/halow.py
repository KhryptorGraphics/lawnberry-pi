"""HaLow link status API.

Exposes the state of the mower's HaLow (S1G) radio link. The mower reaches
the outside world over this radio, and its failure modes are silent - a
station can be associated to the AP while the traffic is not actually
crossing the radio. This endpoint is the operator's window into that.

The link service is a singleton started by the app lifespan; this router
only reads its status and can ask it to re-check now.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ...models.halow_link import HaLowLinkStatus
from ...services.halow_link_service import HaLowLinkService
from ..deps import require_operator_auth

logger = logging.getLogger(__name__)
router = APIRouter()

#: The process-wide link service. Set by the app lifespan.
_halow_link: HaLowLinkService | None = None


def bind_halow_link_service(service: HaLowLinkService | None) -> None:
    """Bind (or unbind) the link service this router reports on."""
    global _halow_link
    _halow_link = service


def get_halow_link_service() -> HaLowLinkService:
    """Return the bound link service.

    Raises:
        HTTPException: 503 when the service is not running.
    """
    if _halow_link is None:
        raise HTTPException(
            status_code=503,
            detail="HaLow link service is not running",
        )
    return _halow_link


@router.get("/halow/link")
async def get_halow_link_status() -> dict[str, Any]:
    """Return the current HaLow link status.

    Returns the link's state, the interface it was read from, whether the
    station is associated and to which access point (SSID, BSSID, and
    whether that is the expected SSID), whether the AP answered the probe
    bound to the HaLow interface (*over the radio*), whether something
    behind the AP answered the same way (``beyond_*``), the interface the
    routing table would use for the AP (information only), the measured
    round-trip time, and any recovery attempts made since the link was last
    healthy.
    """
    service = get_halow_link_service()
    status: HaLowLinkStatus = service.status
    return status.model_dump(mode="json")


@router.post("/halow/link/check", dependencies=[Depends(require_operator_auth)])
async def check_halow_link() -> dict[str, Any]:
    """Force an immediate link check and return the fresh status.

    Useful when the operator suspects the link has dropped but no status
    change has been reported yet.

    The check is **read-only**: it never runs the recovery ladder. This
    endpoint is reachable from the LAN, and a caller polling it must not be
    able to restart the supplicant on the host. Recovery is the background
    monitor's job, and it runs on its own schedule.
    """
    service = get_halow_link_service()
    status = await service.check_once(recover=False)
    return status.model_dump(mode="json")


__all__ = ["bind_halow_link_service", "get_halow_link_service", "router"]
