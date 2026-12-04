"""Health API: liveness endpoints at /health, /healthz and /api/v2/health backed by HealthService.
"""

from fastapi import APIRouter

from ..core.health import HealthService

router = APIRouter()


health_service = HealthService()


@router.get("/health")
def health_root() -> dict:
    """Return aggregated health status for platform monitoring.

    ``evaluate()`` includes the core subsystem rollup (status, message_bus,
    drivers, persistence, safety) used by platform monitors.
    """

    return health_service.evaluate()


@router.get("/api/v2/health")
def health_api_v2() -> dict:
    """Expose health report under the versioned API namespace."""

    return health_service.evaluate()


@router.get("/healthz")
def healthz() -> dict:
    """Tiny liveness endpoint for cheap probes."""
    return {"status": "ok"}
