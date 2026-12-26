"""AI Control API for autonomous mowing (BEAD-302/303).

REST API endpoints for controlling AI-based autonomous mowing.
Provides model loading, inference control, and status monitoring.

Endpoints:
- POST /ai/enable - Start AI navigation (every mission gate; a refusal says why)
- POST /ai/disable - Stop AI navigation (safe stop, model disabled)
- GET /ai/status - Get AI system status
- POST /ai/model - Load a new AI model
- GET /ai/metrics - Get inference performance metrics
- POST /ai/metrics/reset - Reset performance metrics
- GET /ai/health - Health check endpoint
- GET /ai/detectors - Every object detector and what it reports now (advisory)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ...core.off_loop import bulk
from ...core.site import site
from ...models.mission import ObstacleHold
from ...services.ai_inference_service import (
    AIInferenceService,
    get_ai_inference_service,
)
from ...services.cutline_service import get_cutline_service
from ...services.hailo_detections import hailo_detector_entry
from ...services.peer_detector_service import get_peer_detector_service
from ...services.thor_stereo_service import get_thor_stereo_service
from ...services.vision_obstacle_guard import get_vision_obstacle_guard
from ..deps import require_operator_auth

logger = logging.getLogger(__name__)
router = APIRouter()


# ----------------------- Request/Response Models -----------------------


class EnableAIResponse(BaseModel):
    """Response after enabling AI."""

    success: bool
    enabled: bool
    mode: str
    message: str


class LoadModelRequest(BaseModel):
    """Request to load a new AI model."""

    model_path: str = Field(..., description="Path to .hef model file")
    model_name: str | None = Field(None, description="Optional model name override")
    model_version: str | None = Field(None, description="Optional version override")


class LoadModelResponse(BaseModel):
    """Response after loading model."""

    success: bool
    model_name: str
    model_version: str
    model_path: str
    hardware_accelerated: bool
    message: str


class MetricsResponse(BaseModel):
    """Response containing inference metrics."""

    total_inferences: int
    successful_inferences: int
    failed_inferences: int
    safety_overrides: int
    avg_inference_time_ms: float
    min_inference_time_ms: float
    max_inference_time_ms: float
    avg_total_time_ms: float
    inferences_per_second: float
    target_fps: float
    meets_target_fps: bool
    success_rate: float
    high_confidence_count: int
    medium_confidence_count: int
    low_confidence_count: int
    uncertain_count: int
    avg_confidence: float
    model_name: str
    model_version: str
    hardware_accelerated: bool


class StatusResponse(BaseModel):
    """Response containing AI control status."""

    enabled: bool
    mode: str
    model_loaded: bool
    last_prediction: dict[str, Any] | None = None
    prediction_age_ms: float
    hailo_available: bool
    hailo_temperature: float | None = None
    using_hardware: bool
    safety_engaged: bool
    safety_reason: str | None = None
    success_rate: float
    avg_latency_ms: float
    current_fps: float
    #: Why the AI run stands because of the obstacle stop, and since when; null when it does not.
    obstacle_hold: ObstacleHold | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    healthy: bool
    service: str
    initialized: bool
    running: bool
    enabled: bool
    model_loaded: bool
    hardware_available: bool
    message: str


# ----------------------- Dependency Injection -----------------------


async def get_service() -> AIInferenceService:
    """Get the AI inference service instance."""
    service = await bulk.run(get_ai_inference_service)  # the first call reads the configuration
    if not service.initialized:
        await service.initialize()
        await service.start()
    return service


# ----------------------- API Endpoints -----------------------


@router.post(
    "/enable", response_model=EnableAIResponse, dependencies=[Depends(require_operator_auth)]
)
async def enable_ai_control() -> EnableAIResponse:
    """Start AI navigation: ``NavigationService.start_ai_navigation``.

    It passes every gate a mission start passes (E-stop, authorisation, nothing else driving,
    the fix, the saved boundary) and needs a deployed model that the camera service runs. A
    refusal is an answer, not an error: ``success`` is false and ``message`` says why.
    """
    from ...services.navigation_service import NavigationService

    nav = NavigationService.get_instance()
    if await nav.start_ai_navigation():
        return EnableAIResponse(
            success=True, enabled=True, mode="ai_autonomous", message="AI navigation started"
        )
    return EnableAIResponse(
        success=False,
        enabled=False,
        mode="manual",
        message=nav.ai_start_refusal or "AI navigation did not start",
    )


@router.post(
    "/disable", response_model=EnableAIResponse, dependencies=[Depends(require_operator_auth)]
)
async def disable_ai_control() -> EnableAIResponse:
    """Stop AI navigation: ``NavigationService.stop_ai_navigation`` (the loop ends with the safe
    stop, levers neutral and blade off, and the model is disabled)."""
    from ...services.navigation_service import NavigationService

    stopped = await NavigationService.get_instance().stop_ai_navigation()
    return EnableAIResponse(
        success=bool(stopped),
        enabled=False,
        mode="manual",
        message="AI navigation stopped" if stopped else "AI navigation did not confirm the stop",
    )


@router.get("/status", response_model=StatusResponse)
async def get_ai_status(
    service: AIInferenceService = Depends(get_service),  # noqa: B008
) -> StatusResponse:
    """Get current AI control status.

    Returns comprehensive status including model state, inference metrics,
    and safety status.

    Returns:
        Current AI control status.
    """
    try:
        status = service.get_status()
        from ...services.navigation_service import NavigationService

        hold = NavigationService.get_instance().obstacle_hold_report()

        return StatusResponse(
            obstacle_hold=hold if hold is not None and hold.run == "ai" else None,
            enabled=status.enabled,
            # AIControlStatus sets use_enum_values=True, so `mode` is already a
            # plain str once validated -- calling .value on it raises.
            mode=str(status.mode),
            model_loaded=status.model_loaded,
            last_prediction=status.last_prediction,
            prediction_age_ms=status.prediction_age_ms,
            hailo_available=status.hailo_available,
            hailo_temperature=status.hailo_temperature,
            using_hardware=status.using_hardware,
            safety_engaged=status.safety_engaged,
            safety_reason=status.safety_reason,
            success_rate=round(status.success_rate, 4),
            avg_latency_ms=round(status.avg_latency_ms, 2),
            current_fps=round(status.current_fps, 1),
        )

    except Exception as e:
        logger.error(f"Failed to get AI status: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post(
    "/model", response_model=LoadModelResponse, dependencies=[Depends(require_operator_auth)]
)
async def load_model(
    request: LoadModelRequest,
    service: AIInferenceService = Depends(get_service),  # noqa: B008
) -> LoadModelResponse:
    """Load a new AI model.

    Loads a new VLA model from the specified path. The model must be
    in Hailo HEF format.

    Args:
        request: Model loading specification.

    Returns:
        Status of model loading.
    """
    try:
        model_path = Path(request.model_path)

        if not model_path.exists():
            raise HTTPException(
                status_code=404, detail=f"Model file not found: {request.model_path}"
            )

        if not model_path.suffix.lower() == ".hef":
            raise HTTPException(
                status_code=400, detail="Model must be in HEF format (.hef extension)"
            )

        success = await service.load_model(model_path)

        if not success:
            raise HTTPException(status_code=500, detail="Failed to load model")

        health = await service.health_check()

        return LoadModelResponse(
            success=True,
            model_name=health.get("model_name", "unknown"),
            model_version=health.get("model_version", "1.0.0"),
            model_path=str(model_path),
            hardware_accelerated=health.get("hailo", {}).get("hardware_available", False),
            message="Model loaded successfully",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics(
    service: AIInferenceService = Depends(get_service),  # noqa: B008
) -> MetricsResponse:
    """Get inference performance metrics.

    Returns detailed statistics about inference performance including
    timing, confidence distribution, and throughput.

    Returns:
        Inference performance metrics.
    """
    try:
        metrics = service.get_metrics()

        return MetricsResponse(
            total_inferences=metrics.total_inferences,
            successful_inferences=metrics.successful_inferences,
            failed_inferences=metrics.failed_inferences,
            safety_overrides=metrics.safety_overrides,
            avg_inference_time_ms=round(metrics.avg_inference_time_ms, 2),
            min_inference_time_ms=(
                round(metrics.min_inference_time_ms, 2)
                if metrics.min_inference_time_ms != float("inf")
                else 0.0
            ),
            max_inference_time_ms=round(metrics.max_inference_time_ms, 2),
            avg_total_time_ms=round(metrics.avg_total_time_ms, 2),
            inferences_per_second=round(metrics.inferences_per_second, 2),
            target_fps=metrics.target_fps,
            meets_target_fps=metrics.meets_target_fps,
            success_rate=round(metrics.success_rate, 4),
            high_confidence_count=metrics.high_confidence_count,
            medium_confidence_count=metrics.medium_confidence_count,
            low_confidence_count=metrics.low_confidence_count,
            uncertain_count=metrics.uncertain_count,
            avg_confidence=round(metrics.avg_confidence, 3),
            model_name=metrics.model_name,
            model_version=metrics.model_version,
            hardware_accelerated=metrics.hardware_accelerated,
        )

    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/metrics/reset", dependencies=[Depends(require_operator_auth)])
async def reset_metrics(
    service: AIInferenceService = Depends(get_service),  # noqa: B008
) -> dict[str, Any]:
    """Reset inference performance metrics.

    Clears all accumulated statistics and starts fresh.

    Returns:
        Confirmation of metrics reset.
    """
    try:
        service.reset_metrics()

        return {"success": True, "message": "Metrics reset successfully"}

    except Exception as e:
        logger.error(f"Failed to reset metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


# ----------------------- Detectors -----------------------


@router.get("/detectors")
async def get_detectors() -> dict[str, Any]:
    """Every object detector and what it reports now. Advisory, with one exception.

    ``hailo`` is the camera service's detector on the Pi's Hailo and the boxes it found in the
    newest frame it analysed (services/hailo_detections.py); ``alta_npu`` the Alta's NPU detector,
    from its datagrams over the controller link (services/peer_detector_service.py); and
    ``thor_stereo`` the Thor's stereo depth layer, whose results arrive signed over the Alta's
    relay (services/thor_stereo_service.py). Each entry says when it is offline and why.

    ``thor_stereo`` carries one more block: ``guard``, the navigation-level vision guard's last
    verdict. That is the only detector here that can act on the mower -- it may slow or hold an
    autonomous run -- and it still cannot stop it: the ToF obstacle guard and the E-stop do.

    ``gpu_host_name`` is what the dashboard calls the GPU machine (``GPU_HOST_NAME`` in the site
    file); the ids keep their spelling.
    """
    thor = get_thor_stereo_service().status()
    vision_guard = get_vision_obstacle_guard()
    thor["guard"] = None if vision_guard is None else vision_guard.status()
    return {
        "gpu_host_name": site().gpu_host_name,
        "detectors": [
            await hailo_detector_entry(),
            get_peer_detector_service().status(),
            thor,
        ],
    }


@router.get("/cutline")
async def get_cutline() -> dict[str, Any]:
    """The Alta's cut-line segmentation and the boundary fitted to it. ADVISORY ONLY.

    ``services/cutline_service.py``: the newest grid of cut / uncut / not-grass cells from the
    Alta's NPU (``cells``, one hex digit per cell: ``level << 2 | code``), the line between cut
    and uncut grass in fractions of the camera frame (``boundary``) and, once the camera is
    calibrated and its mount measured (``config/cutline.yaml``), on the ground (``ground``).
    Nothing that moves the mower reads it.
    """
    return get_cutline_service().status()


async def _read_capped(request: Request, limit: int) -> bytes:
    """At most ``limit`` bytes of the body: one byte over proves the sender's body is too big."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        chunks.append(chunk)
        total += len(chunk)
        if total >= limit:
            break
    return b"".join(chunks)[:limit]


@router.post("/thor/stereo")
async def thor_stereo_result(request: Request) -> JSONResponse:
    """The Thor's stereo result for one frame (protocol v1), posted by the Alta's relay.

    The relay signs the exact body with the controller link key; this route hands the bytes to
    ``ThorStereoService.ingest``, which checks the source address, the signature, the schema,
    the frame's age and the session's sequence, and answers 202 when it took the result. 503
    when no key is configured (the Pi cannot verify anything), 401 for a wrong source or tag,
    413 over the body limit, 422 for a body that is not a result, 409 for a stale, future or
    replayed one.
    """
    service = get_thor_stereo_service()
    body = await _read_capped(request, service.max_body_bytes + 1)
    source = request.client.host if request.client else ""
    status, payload = service.ingest(body, request.headers.get("X-Link-Signature", ""), source)
    return JSONResponse(payload, status_code=status)


@router.get("/health", response_model=HealthResponse)
async def health_check(
    service: AIInferenceService = Depends(get_service),  # noqa: B008
) -> HealthResponse:
    """Health check for AI inference service.

    Returns service health status for monitoring.

    Returns:
        Health check result.
    """
    try:
        health = await service.health_check()

        healthy = health.get("initialized", False) and health.get("running", False)

        message = "AI inference service healthy"
        if not health.get("initialized", False):
            message = "Service not initialized"
        elif not health.get("running", False):
            message = "Service not running"
        elif not health.get("model_loaded", False):
            message = "No model loaded (using simulation)"

        return HealthResponse(
            healthy=healthy,
            service="ai_inference",
            initialized=health.get("initialized", False),
            running=health.get("running", False),
            enabled=health.get("enabled", False),
            model_loaded=health.get("model_loaded", False),
            hardware_available=health.get("hailo", {}).get("hardware_available", False),
            message=message,
        )

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            healthy=False,
            service="ai_inference",
            initialized=False,
            running=False,
            enabled=False,
            model_loaded=False,
            hardware_available=False,
            message=f"Health check failed: {str(e)}",
        )


__all__ = ["router"]
