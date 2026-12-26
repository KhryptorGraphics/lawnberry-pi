"""Thor link and training-upload status (W6/W7). Read-only.

- GET /thor/link    - the link: running, fresh, plan age, and whether its geofence is the saved
                      mowing boundary (the two fences a Thor plan passes)
- GET /thor/uploads - the training-upload queue (``THOR_UPLOAD_ENABLED=1``)

Both answers carry ``gpu_host_name``, what the dashboard calls the GPU machine
(``GPU_HOST_NAME`` in the site file).
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, Query, Request

from ...core.off_loop import bulk
from ...core.site import site
from ...services.thor_link_wiring import (
    ThorLinkConfigError,
    compare_fence_with_saved_map,
    detections_off_reason,
    load_thor_link_settings,
)

router = APIRouter()


@router.get("/link")
async def thor_link_status(request: Request) -> dict[str, Any]:
    """The Thor link as it runs now: fresh (a downlink inside the timeout), the age of the plan
    it follows, its geofence against the saved map, and its counters; why it is off when it
    is."""
    runtime = getattr(request.app.state, "thor_link", None)
    error = getattr(request.app.state, "thor_link_error", None)
    name = {"gpu_host_name": site().gpu_host_name}
    if runtime is None:
        try:
            settings = await bulk.run(load_thor_link_settings)
        except ThorLinkConfigError as exc:
            return {"running": False, "enabled": None, "error": error or str(exc), **name}
        return {
            **name,
            "running": False,
            "enabled": settings.enabled,
            "error": error,
            "fresh": False,
            "plan_age_s": None,
            "geofence": await bulk.run(compare_fence_with_saved_map, settings.geofence),
            "detections": {"reason": detections_off_reason(settings.detections)},
        }
    link = runtime.link
    return {
        **name,
        "running": True,
        "enabled": True,
        "error": None,
        "fresh": link.link_fresh(),
        "plan_age_s": link.plan_age_s(),
        "geofence": await bulk.run(compare_fence_with_saved_map, runtime.settings.geofence),
        **runtime.status(),
    }


@router.get("/uploads")
async def thor_uploads(limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    """The training-upload queue: each recorded session's upload to the Thor, newest first."""
    from ...services.thor_uploader import get_thor_uploader

    uploader = get_thor_uploader()
    return {
        "gpu_host_name": site().gpu_host_name,
        "enabled": os.getenv("THOR_UPLOAD_ENABLED", "0") == "1",
        "running": uploader.initialized,
        "server": uploader.config.thor_base_url,
        "tasks": [task.to_dict() for task in uploader.list_tasks(limit=limit)],
    }
