import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.dashboard import router as dashboard_router
from .api.fusion import router as fusion_router
from .api.health import router as health_router
from .api.metrics import router as metrics_router
from .api.mission import router as mission_router
from .api.motors import router as motors_router
from .api.navigation import router as navigation_router
from .api.rest import legacy_router as rest_legacy_router
from .api.rest import router as rest_router
from .api.rest_v1 import router as rest_v1_router
from .api.routers import ai_control as ai_control_router
from .api.routers import auth as auth_router
from .api.routers import autonomy as autonomy_router
from .api.routers import camera as camera_router
from .api.routers import capture as capture_router
from .api.routers import halow as halow_router
from .api.routers import maintenance as maintenance_router
from .api.routers import maps as maps_router
from .api.routers import planning as planning_router
from .api.routers import recording as recording_router
from .api.routers import sensors as sensors_router
from .api.routers import settings as settings_router
from .api.routers import telemetry as telemetry_router
from .api.routers import tractor as tractor_router
from .api.routers import weather as weather_router
from .api.safety import router as safety_router
from .api.status import router as status_router
from .core.config_loader import ConfigLoader
from .core.env_validation import validate_environment
from .middleware.api_key_auth import register_api_key_auth_middleware
from .middleware.correlation import register_correlation_middleware
from .middleware.input_validation import register_input_validation_middleware
from .middleware.rate_limiting import register_global_rate_limiter
from .middleware.sanitization import register_sanitization_middleware
from .middleware.security import register_security_middleware
from .nav.gps_degradation import GPSDegradationMonitor
from .safety.estop_handler import EstopHandler
from .safety.motor_authorization import MotorAuthorization
from .safety.safety_monitor import get_safety_monitor
from .safety.safety_triggers import set_safety_event_handler
from .safety.safety_validator import validate_on_start
from .safety.tractor_safety_monitor import TractorSafetyMonitor
from .safety.watchdog import Watchdog
from .services.camera_stream_service import camera_service
from .services.halow_link_service import HaLowLinkConfig, HaLowLinkService
from .services.robohat_service import initialize_robohat_service, shutdown_robohat_service
from .services.tractor_service import get_tractor_service
from .services.websocket_hub import websocket_hub

# Load .env early so secrets like NTRIP_* are available under systemd
try:
    from dotenv import load_dotenv

    # Load from project root working directory
    load_dotenv(dotenv_path=os.path.join(os.getcwd(), ".env"), override=False)
except Exception:
    # Safe to continue without .env
    pass

_log = logging.getLogger(__name__)


def _halow_link_config() -> HaLowLinkConfig:
    """Build the HaLow link monitor's configuration from the environment.

    Every other value has a working default, so the monitor runs without any
    configuration. The environment exists so a deployment can point it at a
    different AP or interface without a code change.

    Two addresses are the exception - both have **no default**.

    ``HALOW_LOCAL_ADDR`` is the address this host holds on the HaLow subnet,
    and it is specific to the board - a hard-coded one would be wrong on any
    other board, and adding a duplicate address to a shared /16 creates an
    ARP conflict while appearing to succeed. When it is unset, address
    re-application is disabled and the service only reports and recovers the
    association.

    ``HALOW_PEER_ADDR`` is the peer to probe. The retired ``10.41.254.1``
    fallback reached an AP that no longer exists, so there is none: when it
    is unset the monitor reports ``LinkState.UNKNOWN`` with
    ``PEER_NOT_CONFIGURED`` and runs no ``ip route get`` or ``ping``.
    """
    iface = os.getenv("HALOW_IFACE") or None
    peer = os.getenv("HALOW_PEER_ADDR") or None
    local = os.getenv("HALOW_LOCAL_ADDR") or None
    interval = os.getenv("HALOW_CHECK_INTERVAL_S")
    # Recovery actuates privileged operations (`ip addr add` needs
    # CAP_NET_ADMIN; restarting the supplicant needs a polkit grant). The
    # backend's unit grants neither, and the address and the supplicant are
    # already owned by the privileged halow-link ladder - so this is off by
    # default and the status reports which mode is active.
    enable_recovery = os.getenv("HALOW_ENABLE_RECOVERY", "0") == "1"
    return HaLowLinkConfig(
        interface=iface,
        peer_addr=peer,
        local_addr=local,
        enable_recovery=enable_recovery,
        check_interval_s=float(interval) if interval else 10.0,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    # Load configuration (hardware + safety limits) and attach to app.state
    loader = ConfigLoader()
    hardware_cfg, safety_limits = loader.get()
    app.state.config_loader = loader
    app.state.hardware_config = hardware_cfg
    app.state.safety_limits = safety_limits
    websocket_hub.bind_app_state(app.state)

    # Small boot hook: ensure dual VL53L0X are addressed uniquely via XSHUT (left 0x29, right default 0x30)  # noqa: E501
    try:
        if os.getenv("SIM_MODE", "0") == "0":
            tc = getattr(hardware_cfg, "tof_config", None)
            if (
                tc
                and getattr(tc, "left_shutdown_gpio", None) is not None
                and getattr(tc, "right_shutdown_gpio", None) is not None
            ):
                try:
                    # Lazy import to keep CI SIM-safe
                    from .drivers.sensors.vl53l0x_driver import (
                        ensure_pair_addressing,  # type: ignore
                    )

                    right_addr = getattr(tc, "right_address", 0x30) or 0x30
                    ok = await ensure_pair_addressing(
                        tc.left_shutdown_gpio, tc.right_shutdown_gpio, right_addr=int(right_addr)
                    )
                    _log.info(
                        "ToF XSHUT pair addressing %s (left_gpio=%s right_gpio=%s right_addr=0x%x)",
                        "completed" if ok else "skipped",
                        tc.left_shutdown_gpio,
                        tc.right_shutdown_gpio,
                        int(right_addr),
                    )
                except Exception as e:  # pragma: no cover - hardware dependent
                    _log.warning("ToF pair addressing failed: %s", e)
    except Exception:
        pass
    # Start GPS degradation monitor
    app.state.gps_deg_monitor = GPSDegradationMonitor()
    await app.state.gps_deg_monitor.start()

    # Start the HaLow link monitor. The mower's link to the outside world is
    # a HaLow radio, and its failures are silent: the station can stay
    # associated while the traffic is not crossing the radio. This service
    # watches that path and recovers the link when it drops.
    #
    # It is started unconditionally (not only in SIM_MODE) because the whole
    # point is to watch the real link. On a host with no HaLow radio it
    # simply reports UNKNOWN and does nothing.
    halow_link = HaLowLinkService(_halow_link_config())
    try:
        await halow_link.start()
        app.state.halow_link = halow_link
        halow_router.bind_halow_link_service(halow_link)
    except Exception:
        _log.exception("HaLow link service failed to start")

    # Validate safety limits at startup and attach report
    try:
        ok, report = validate_on_start(loader)
        app.state.safety_validation = report
    except Exception:
        _log.exception("Safety limits validation failed at startup")

    # Initialize safety monitor and wire interlock event bridge
    monitor = get_safety_monitor()

    async def _event_bridge(action, interlock):
        try:
            await monitor.handle_interlock_event(action, interlock)
        except Exception:
            pass

    # wrap event bridge to work with sync trigger calls
    def _handler(action, interlock):
        import asyncio as _asyncio

        try:
            loop = _asyncio.get_running_loop()
            loop.create_task(monitor.handle_interlock_event(action, interlock))
        except RuntimeError:
            _asyncio.run(monitor.handle_interlock_event(action, interlock))

    set_safety_event_handler(_handler)
    # Initialize hardware services (best-effort; keep SIM-safe)
    try:
        await initialize_robohat_service()
    except Exception:
        pass
    try:
        tractor = get_tractor_service()
        if tractor.enabled:
            await tractor.initialize()
            # Constitution Principle VI follow-up (Sync Impact Report, v3.0.0):
            # IMU tilt-cutoff and a motor-watchdog heartbeat were never wired to
            # tractor_service.py. Both close here: a dedicated EstopHandler (not
            # tied to the tractor's own authorize()/revoke(), which is already
            # live via the API) so a timeout still calls tractor.emergency_stop()
            # through the watchdog's on_timeout hook, and a 20Hz monitor task
            # whose own liveness doubles as the heartbeat source.
            tractor_watchdog = Watchdog(
                EstopHandler(MotorAuthorization()),
                timeout_ms=safety_limits.watchdog_timeout_ms,
                on_timeout=tractor.emergency_stop,
            )
            tractor_safety_monitor = TractorSafetyMonitor(
                tractor,
                tractor_watchdog,
                tilt_threshold_degrees=safety_limits.tilt_threshold_degrees,
            )
            await tractor_watchdog.start()
            await tractor_safety_monitor.start()
            app.state.tractor_watchdog = tractor_watchdog
            app.state.tractor_safety_monitor = tractor_safety_monitor
    except Exception:
        _log.exception("Tractor service initialization failed")
    # camera-stream.service is the sole camera owner in production (the
    # constitution reserves the camera to it; the backend consumes frames
    # over its IPC socket, see api/routers/camera.py). Only embed a camera
    # instance here in SIM_MODE, where there's no real device to contend
    # for and other code paths expect simulated telemetry.camera data.
    if os.getenv("SIM_MODE", "0") == "1":
        try:
            await camera_service.initialize()
            await camera_service.start_streaming()
        except Exception:
            pass
    await websocket_hub.start_telemetry_loop()
    yield
    # Shutdown
    set_safety_event_handler(None)
    if getattr(app.state, "gps_deg_monitor", None):
        await app.state.gps_deg_monitor.stop()
    if getattr(app.state, "halow_link", None):
        await app.state.halow_link.stop()
    halow_router.bind_halow_link_service(None)
    if getattr(app.state, "tractor_safety_monitor", None):
        await app.state.tractor_safety_monitor.stop()
    if getattr(app.state, "tractor_watchdog", None):
        await app.state.tractor_watchdog.stop()
    await websocket_hub.stop_telemetry_loop()
    if os.getenv("SIM_MODE", "0") == "1":
        try:
            await camera_service.shutdown()
        except Exception:
            pass
    try:
        await shutdown_robohat_service()
    except Exception:
        pass


app = FastAPI(
    title="LawnBerry Pi v2",
    description="Autonomous robotic lawn mower backend API",
    version="2.0.0",
    lifespan=lifespan,
)

# Validate environment early
try:
    if not validate_environment():
        _log.error(
            "Environment validation failed; service will continue but endpoints may be restricted"
        )
except Exception:
    _log.exception("Environment validation crashed")

# Middleware order: global limit -> input validation -> security -> API key -> correlation -> sanitization  # noqa: E501
register_global_rate_limiter(app)
register_input_validation_middleware(app)
register_security_middleware(app)
register_api_key_auth_middleware(app)
register_correlation_middleware(app)
register_sanitization_middleware(app)

app.include_router(rest_router, prefix="/api/v2")
app.include_router(auth_router.router, prefix="/api/v2")
app.include_router(telemetry_router.router, prefix="/api/v2")
app.include_router(sensors_router.router, prefix="/api/v2")
app.include_router(maintenance_router.router, prefix="/api/v2")
app.include_router(recording_router.router, prefix="/api/v2/recording", tags=["recording"])
app.include_router(camera_router.router, prefix="/api/v2/camera", tags=["camera"])
app.include_router(ai_control_router.router, prefix="/api/v2/ai", tags=["ai"])
app.include_router(maps_router.router, prefix="/api/v2", tags=["maps"])
app.include_router(autonomy_router.router, prefix="/api/v2", tags=["autonomy"])
app.include_router(tractor_router.router, prefix="/api/v2", tags=["tractor"])
app.include_router(capture_router.router, prefix="/api/v2", tags=["capture"])
app.include_router(halow_router.router, prefix="/api/v2", tags=["halow"])
app.include_router(settings_router.router, prefix="/api/v2", tags=["settings"])
app.include_router(weather_router.router, prefix="/api/v2", tags=["weather"])
app.include_router(planning_router.router, prefix="/api/v2", tags=["planning"])
app.include_router(rest_legacy_router)
app.include_router(metrics_router)
app.include_router(status_router)
app.include_router(navigation_router)
app.include_router(motors_router, prefix="/api/v2")
app.include_router(safety_router, prefix="/api/v2")
app.include_router(fusion_router)
app.include_router(dashboard_router)
app.include_router(health_router)
app.include_router(mission_router)

app.include_router(rest_v1_router, prefix="/api/v1")


# Root endpoint with API information
@app.get("/")
def root():
    return {
        "service": "LawnBerry Pi v2 Backend API",
        "version": "2.0.0",
        "status": "running",
        "api_docs": "/docs",
        "api_redoc": "/redoc",
        "api_endpoints": {
            "health": "/health",
            "api_v2": "/api/v2",
            "websocket_telemetry": "/api/v2/ws/telemetry",
        },
        "key_endpoints": [
            "/api/v2/health/liveness",
            "/api/v2/health/readiness",
            "/api/v2/dashboard/status",
            "/api/v2/dashboard/telemetry",
            "/api/v2/docs/list",
        ],
    }
