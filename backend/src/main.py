"""FastAPI application entrypoint: builds the app, mounts the API routers and middleware, and runs
service startup and shutdown in the lifespan handler.
"""

import asyncio
import gc
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.dashboard import router as dashboard_router
from .api.fusion import router as fusion_router
from .api.health import router as health_router
from .api.metrics import router as metrics_router
from .api.mission import router as mission_router
from .api.navigation import router as navigation_router
from .api.rest import legacy_router as rest_legacy_router
from .api.rest import router as rest_router
from .api.rest_v1 import router as rest_v1_router
from .api.routers import ai_control as ai_control_router
from .api.routers import auth as auth_router
from .api.routers import autonomy as autonomy_router
from .api.routers import camera as camera_router
from .api.routers import capture as capture_router
from .api.routers import controllers as controllers_router
from .api.routers import coverage as coverage_router
from .api.routers import diagnostics as diagnostics_router
from .api.routers import halow as halow_router
from .api.routers import history as history_router
from .api.routers import maintenance as maintenance_router
from .api.routers import map_imagery as map_imagery_router
from .api.routers import maps as maps_router
from .api.routers import ops as ops_router
from .api.routers import planning as planning_router
from .api.routers import recording as recording_router
from .api.routers import rtk_base as rtk_base_router
from .api.routers import schedules as schedules_router
from .api.routers import sensors as sensors_router
from .api.routers import settings as settings_router
from .api.routers import teach as teach_router
from .api.routers import telemetry as telemetry_router
from .api.routers import thor as thor_router
from .api.routers import tractor as tractor_router
from .api.routers import weather as weather_router
from .api.safety import router as safety_router
from .api.status import router as status_router
from .cli.outputs_guard import SOCKET_ENV, GuardLink
from .cli.safe_outputs import outputs_of, record_outputs
from .core.config_loader import ConfigLoader
from .core.env_validation import validate_environment
from .core.network_posture import log_network_posture
from .core.observability import observability
from .core.off_loop import bulk
from .core.service_manager import beat, notify
from .core.simulation import is_simulation_mode
from .core.site import site
from .middleware.api_key_auth import register_api_key_auth_middleware
from .middleware.body_limit import register_body_limit_middleware
from .middleware.correlation import register_correlation_middleware
from .middleware.input_validation import register_input_validation_middleware
from .middleware.rate_limiting import register_global_rate_limiter
from .middleware.sanitization import register_sanitization_middleware
from .middleware.security import register_security_middleware
from .nav.gps_degradation import GPSDegradationMonitor
from .safety.estop_handler import restore_latch, warm_up_latch_writer
from .safety.obstacle_stop import configure_obstacle_guard, get_obstacle_guard
from .safety.safety_monitor import get_safety_monitor
from .safety.safety_triggers import set_safety_event_handler
from .safety.safety_validator import validate_on_start
from .safety.tractor_safety_monitor import (
    TractorSafety,
    TractorSafetyMonitor,
    fail_tractor_closed,
    start_tractor_safety,
    stop_tractor_safety,
)
from .scheduler.history_recorder import get_history_recorder
from .scheduler.schedule_runner import get_schedule_runner
from .services import controller_link_report
from .services.camera_stream_service import camera_service
from .services.controller_link_service import get_controller_link_service
from .services.cutline_service import get_cutline_service
from .services.halow_link_service import (
    HaLowLinkConfig,
    HaLowLinkService,
    ssid_from_supplicant,
)
from .services.navigation_service import NavigationService
from .services.peer_detector_service import get_peer_detector_service
from .services.perimeter_recorder import get_perimeter_recorder
from .services.teach_quality import sensor_manager_provider
from .services.teach_service import get_teach_service
from .services.thor_link_wiring import start_thor_link_for_app, stop_thor_link_for_app
from .services.thor_stereo_service import get_thor_stereo_service
from .services.thor_stereo_wiring import (
    load_stereo_config,
    start_thor_stereo_for_app,
    stop_thor_stereo_for_app,
)
from .services.tractor_service import get_tractor_service
from .services.vision_obstacle_guard import (
    CompositeObstacleGuard,
    VisionObstacleGuard,
    set_vision_obstacle_guard,
)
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

# Longest the shutdown may wait for the tractor outputs to be parked.
SHUTDOWN_PARK_TIMEOUT_S = 3.0


async def _park_tractor_for_shutdown() -> None:
    """Leave the actuators safe when the process stops.

    The PCA9685 holds its last pulse and systemd restarts the backend only
    after 10 s or more, so a shutdown that wrote nothing would leave the levers
    where they were until the unit's ``cli/safe_outputs.py`` runs at the end of
    it. Written directly, not through the E-stop latch, so a deploy does not
    need an operator clear. Bounded: shutdown must not hang.
    """
    try:
        from .safety.estop_handler import halt_autonomy

        halt_autonomy("shutdown")  # nothing may command the levers again after the park
        tractor = get_tractor_service()
        if not (tractor.enabled or tractor.initialized):
            return
        failed = await asyncio.wait_for(tractor.park(), timeout=SHUTDOWN_PARK_TIMEOUT_S)
        if failed:
            _log.error("Shutdown: tractor outputs NOT confirmed safe: %s", ", ".join(failed))
        else:
            _log.info(
                "Shutdown: tractor outputs parked (levers neutral, throttle idle, relays off)"
            )
    except Exception:
        _log.exception("Shutdown: parking the tractor outputs failed")


def _outputs_in_use() -> bool:
    """An output is off its safe state, or one accepted command away from it."""
    tractor = get_tractor_service()
    if not tractor.enabled:
        return False
    state = tractor.state
    return bool(
        state.authorized
        or state.left_lever
        or state.right_lever
        or state.throttle
        or tractor.blade_pto.state
        or tractor.engine_kill.state
    )


async def _stop_without_guard() -> None:
    """The outputs guard is lost while the mower may move: nothing would end a hang in time."""
    await get_tractor_service().emergency_stop("outputs_guard_lost")


def _halow_link_config() -> HaLowLinkConfig:
    """Build the HaLow link monitor's configuration from the environment.

    The interface is found by its driver and the timings have defaults, so the monitor runs
    without any configuration. Three values have **no default**, because each is a fact about
    one deployment that a guess would get wrong:

    - ``HALOW_PEER_ADDR``: the access point the check probes over the radio
      (docs/halow-topology.md names it). Unset, nothing is probed and the link reads
      ``unknown`` with "peer not configured": probing an address nobody gave would report a
      healthy radio as broken.
    - ``HALOW_EXPECTED_SSID``: the access point this station should be on. Unset, it is read
      from the station's own supplicant file
      (``ssid_from_supplicant``), so the access point does not have to be written twice; when
      that file is absent too, the SSID is reported but not judged.
    - ``HALOW_LOCAL_ADDR``: the address this host holds on the HaLow subnet, specific to the
      board - a hard-coded one would be wrong on any other board, and adding a duplicate
      address to a shared /16 creates an ARP conflict while appearing to succeed. When it is
      unset, address re-application is disabled and the service only reports and recovers the
      association.

    ``HALOW_BEYOND_ADDR`` replaces the address the second probe asks behind the access point;
    unset, that is the gateway of the HaLow interface's own default route.

    docs/halow-topology.md lists every key.
    """
    iface = os.getenv("HALOW_IFACE") or None
    peer = os.getenv("HALOW_PEER_ADDR") or None
    # The station's supplicant file already names the access point the radio joins, so the
    # expected SSID is derived from it rather than requiring a second key to agree.
    expected_ssid = os.getenv("HALOW_EXPECTED_SSID") or ssid_from_supplicant()
    local = os.getenv("HALOW_LOCAL_ADDR") or None
    interval = os.getenv("HALOW_CHECK_INTERVAL_S")
    if peer is None:
        _log.warning(
            "HaLow link: HALOW_PEER_ADDR is not set; the link will report unknown "
            "(set it in /etc/default/halow-routing)"
        )
    # Recovery actuates privileged operations (`ip addr add` needs
    # CAP_NET_ADMIN; restarting the supplicant needs a polkit grant). The
    # backend's unit grants neither, and the address and the supplicant are
    # already owned by the privileged halow-link ladder - so this is off by
    # default and the status reports which mode is active.
    enable_recovery = os.getenv("HALOW_ENABLE_RECOVERY", "0") == "1"
    return HaLowLinkConfig(
        interface=iface,
        peer_addr=peer,
        beyond_addr=os.getenv("HALOW_BEYOND_ADDR") or None,
        expected_ssid=expected_ssid,
        local_addr=local,
        enable_recovery=enable_recovery,
        check_interval_s=float(interval) if interval else 10.0,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    observability.start_writing()
    # Say who is believed to name the client address (trusted forwarders, uvicorn's own proxy
    # handling): a typo in LAWN_BERRY_TRUSTED_PROXIES must be visible, not silently widening.
    log_network_posture()
    # Load configuration (hardware + safety limits) and attach to app.state
    loader = ConfigLoader()
    hardware_cfg, safety_limits = loader.get()
    app.state.config_loader = loader
    app.state.hardware_config = hardware_cfg
    app.state.safety_limits = safety_limits
    websocket_hub.bind_app_state(app.state)
    warm_up_latch_writer()  # the latch writer's thread exists before any stop can need it
    # A restart must not silently drop an E-stop: come up latched if we went down latched.
    if restore_latch():
        _log.warning("E-stop latch restored from the previous run; an operator clear is required")
    # Built now, before anything is driven: the first request for /docs would hold the event loop
    # for 0.3 s and more.
    try:
        await bulk.run(app.openapi)
    except Exception:
        _log.exception("The API description could not be built; /docs will not work")

    # Small boot hook: ensure dual VL53L0X are addressed uniquely via XSHUT (left 0x29, right default 0x30)  # noqa: E501
    try:
        if not is_simulation_mode():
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
                    bus = int(getattr(tc, "bus", None) or 1)  # the driver's default bus is 1
                    ok = await ensure_pair_addressing(
                        tc.left_shutdown_gpio,
                        tc.right_shutdown_gpio,
                        right_addr=int(right_addr),
                        bus=bus,
                    )
                    _log.info(
                        "ToF XSHUT pair addressing %s (bus=%d left_gpio=%s right_gpio=%s "
                        "right_addr=0x%x)",
                        "completed" if ok else "skipped",
                        bus,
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
        controller_link_report.bind_halow_link_service(halow_link)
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
    app.state.tractor_safety = TractorSafety()
    # Thor stereo (the third perception layer): the result endpoint's service first, then the
    # navigation-level vision guard that reads it. The composite keeps the ToF guard
    # authoritative -- a vision "clear" can only ever lower a cap, never raise one -- and the
    # vision guard fails open, so a Thor that is off leaves the ToF chain alone.
    start_thor_stereo_for_app(app)
    stereo_cfg = load_stereo_config()
    tof_guard = configure_obstacle_guard(safety_limits)
    vision_guard = VisionObstacleGuard(
        get_thor_stereo_service(), safety_limits.obstacle_stop, stereo_cfg.guard
    )
    obstacle_limiter = CompositeObstacleGuard(tof_guard, vision_guard)
    set_vision_obstacle_guard(vision_guard)
    tractor = None
    guard_link: GuardLink | None = None
    try:
        tractor = get_tractor_service()
        tractor.tilt_limit_deg = safety_limits.tilt_threshold_degrees
        # R17: blade-on and every autonomous start need the operator's attestation, armed
        # before the outputs come up; a null distance (N not given) keeps the gate unmet.
        tractor.arm_attestation(safety_limits.attestation_clear_distance_m)
        # R4/R19: the engine mark is the charging voltage. Both null until measured, which
        # means "not calibrated" and refuses blade-on and missions.
        tractor.engine_running_voltage = safety_limits.engine_running_voltage
        tractor.engine_running_sustain_s = safety_limits.engine_running_sustain_s or 0.0
        navigation = NavigationService.get_instance()
        navigation.sensor_loss_grace_s = safety_limits.sensor_loss_grace_s
        # Navigation hooks at the tractor's chokepoints (F18/F26): while an autonomous run's
        # obstacle gate holds, blade-on is refused from every source; non-manual lever
        # commands are capped by the obstacle guard (a hold: neutral and blade off). The
        # guard is configured here once; the obstacle monitor below reuses the same object.
        tractor.attach_blade_permit("navigation", navigation.blade_permit)
        tractor.attach_motion_limiter(obstacle_limiter)
        if tractor.enabled:
            # What is safe for each output, for the run after this process has died. Before the
            # first write: without the record the outputs are not driven (the except below).
            if record_outputs(tractor.settings) is None and not is_simulation_mode():
                _log.warning(
                    "Not started by lawnberry-backend.service: nothing returns the levers to "
                    "neutral or drops the relays if this process dies"
                )
            # The outputs guard ends this process when its event loop hangs. Authorise is refused
            # until it answers. A simulation has no outputs, unless one is told where a guard is.
            if not is_simulation_mode() or os.getenv(SOCKET_ENV):
                limit_s = safety_limits.outputs_guard_timeout_ms / 1000.0
                guard_link = GuardLink(outputs_of(tractor.settings), limit_s)
                guard_link.beat(False)
                tractor.attach_outputs_guard(guard_link.refusal)
            # Loading the sensor drivers holds the event loop, on a slow disk for longer than the
            # window of the watchdog below. Before it runs, or it latches the E-stop for that.
            try:
                await websocket_hub._ensure_sensor_manager()
            except Exception:
                _log.exception("Sensor set-up failed; the telemetry loop tries again")
            await tractor.initialize()
            # Two-source watchdog (F08): the actuation self-check (the PCA9685 read back on
            # its writer thread) and the tilt monitor's completed cycle. A trip latches the
            # E-stop and drives tractor.emergency_stop("watchdog"), repeated while a source
            # is silent. Fails closed if anything does not start.
            app.state.tractor_safety = await start_tractor_safety(
                tractor,
                watchdog_timeout_ms=safety_limits.watchdog_timeout_ms,
                tilt_threshold_degrees=safety_limits.tilt_threshold_degrees,
            )
        else:
            # Tilt protection must not depend on the actuation-platform decision. Run the
            # monitor without a watchdog: it reports roll/pitch and
            # tilt_protection_active, and its blade-off path stays guarded by the platform.
            # Not named `monitor`: the interlock event handler above closes over that name (the
            # SafetyMonitor), and rebinding it sent every interlock event to this object.
            tilt_monitor = TractorSafetyMonitor(
                tractor, None, tilt_threshold_degrees=safety_limits.tilt_threshold_degrees
            )
            await tilt_monitor.start()
            app.state.tractor_safety = TractorSafety(monitor=tilt_monitor)
    except Exception:
        _log.exception("Tractor service initialization failed")
        if tractor is not None and tractor.enabled:
            await fail_tractor_closed(tractor)
    app.state.tractor_watchdog = app.state.tractor_safety.watchdog
    app.state.tractor_safety_monitor = app.state.tractor_safety.monitor
    # Obstacle stop (F26): fail-closed ToF guard caps/holds autonomous motion; the monitor
    # samples the cached ToF readings at 20 Hz and stands an autonomous run down on a hold.
    try:
        from .safety.obstacle_stop import ObstacleStopMonitor

        nav = NavigationService.get_instance()
        guard = get_obstacle_guard()  # the ToF guard the monitor samples and publishes on
        # The nav's per-tick gate reads the composite, so a ToF OR vision hold stands down an
        # autonomous run; the monitor below stays on the ToF guard alone.
        nav.attach_obstacle_guard(obstacle_limiter)
        # Battery and temperature are raised here too: this loop already has the sensor
        # manager's readings, and the trigger manager had no live caller (R13).
        from .safety.live_triggers import LiveSafetyTriggers
        from .safety.safety_triggers import get_safety_trigger_manager

        app.state.live_safety_triggers = LiveSafetyTriggers(
            get_safety_trigger_manager(),
            low_voltage_v=safety_limits.battery_low_voltage,
            critical_voltage_v=safety_limits.battery_critical_voltage,
            sustain_s=safety_limits.battery_sustain_s,
            high_temperature_c=safety_limits.high_temperature_celsius,
            tractor=tractor,
        )
        app.state.obstacle_monitor = ObstacleStopMonitor(
            guard,
            lambda: getattr(app.state, "sensor_manager", None),
            hold_handlers=(nav.hold_for_obstacle,),
            autonomy_active=nav.autonomy_active,
            live_triggers=app.state.live_safety_triggers,
        )
        await app.state.obstacle_monitor.start()
    except Exception:
        _log.exception("Obstacle stop monitor start failed")
    # Thor link (W7): OFF unless config/thor_link.yaml enables it. After the tractor safety and
    # the obstacle monitor, which it requires; never raises (a refusal is logged and kept in
    # app.state.thor_link_error, and the mower stays on local control only).
    await start_thor_link_for_app(app)
    # Thor training uploads (W6): OFF unless THOR_UPLOAD_ENABLED=1. Started here, not at the
    # first recording stop, so a queue the last run left on disk resumes at boot.
    if os.getenv("THOR_UPLOAD_ENABLED", "0") == "1":
        try:
            from .services.thor_uploader import get_thor_uploader

            uploader = get_thor_uploader()
            if await uploader.initialize():
                await uploader.start_processing()
            else:
                _log.error(
                    "%s uploader did not initialize; recorded sessions stay on disk",
                    site().gpu_host_name,
                )
        except Exception:
            _log.exception("%s uploader start failed", site().gpu_host_name)
    # Peer heartbeat between the two controllers. No socket until
    # config/controllers.yaml and the shared key are set (never in SIM). A lost
    # peer stops the mower (owner ruling R36).
    try:
        await get_controller_link_service().start()
    except Exception:
        _log.exception("Controller link start failed")
    # Advisory detections of the Alta's NPU, over the same cable (docs/alta-npu-detections.md).
    # Shown to the operator only; a no-op without the link key and addresses, never in SIM.
    try:
        await get_peer_detector_service().start()
    except Exception:
        _log.exception("Alta NPU detection receiver start failed")
    # The Alta's cut-line segmentation, same cable, port 47803 (docs/alta-cutline.md). Advisory:
    # shown to the operator only; a no-op without the link key and addresses, never in SIM.
    try:
        await get_cutline_service().start()
    except Exception:
        _log.exception("Alta cut-line receiver start failed")
    # camera-stream.service is the sole camera owner in production (the
    # constitution reserves the camera to it; the backend consumes frames
    # over its IPC socket, see api/routers/camera.py). Only embed a camera
    # instance here in SIM_MODE, where there's no real device to contend
    # for and other code paths expect simulated telemetry.camera data.
    if is_simulation_mode():
        try:
            await camera_service.initialize()
            await camera_service.start_streaming()
        except Exception:
            pass
    # Schedules only raise reminders and the recorder only reads mission state:
    # neither starts, resumes or drives anything.
    try:
        await get_schedule_runner().start()
    except Exception:
        _log.exception("Schedule runner start failed")
    try:
        await get_history_recorder().start()
    except Exception:
        _log.exception("Job history recorder start failed")
    # Teach-and-repeat only reads the GPS. A recording left active by the last
    # run comes back paused; nothing samples until the operator resumes it.
    try:
        teach = get_teach_service()
        teach.set_provider(
            sensor_manager_provider(lambda: getattr(app.state, "sensor_manager", None))
        )
        await teach.startup()
    except Exception:
        _log.exception("Teach service start failed")
    await websocket_hub.start_telemetry_loop()
    # Python's garbage collector stops every thread while it looks at all objects: up to 226 ms on
    # the Pi 5, every five minutes. Nearly all are the libraries loaded by now; it leaves them out.
    gc.freeze()
    # From here on systemd ends a process whose event loop hangs. The beat goes on through the
    # shutdown below, which also runs when uvicorn stops by itself.
    notify("READY=1")
    heartbeat = asyncio.create_task(
        beat(_outputs_in_use, guard_link, _stop_without_guard), name="heartbeat"
    )
    yield
    # Shutdown. The Thor link first: nothing that can command motion may outlive the park.
    await stop_thor_link_for_app(app)
    # Then the park, while the watchdog is still being fed: stopping the monitor first would
    # let the watchdog time out and latch across the restart.
    await _park_tractor_for_shutdown()
    if guard_link is not None:
        guard_link.goodbye()  # a stop or a restart on purpose is no fault
    # The stereo result service holds no socket or task; dropping it means a late result is
    # refused (the process-wide default has no key) instead of landing in a half-stopped app.
    # The vision guard that reads it goes with it: a guard left installed would report on a
    # service that no longer exists (and leaked into the next app in the same process).
    stop_thor_stereo_for_app(app)
    set_vision_obstacle_guard(None)
    # Before the uploader and the sensors go: the file still has to be finished and queued.
    try:
        await get_perimeter_recorder().shutdown()
    except Exception:
        _log.exception("The running recording could not be saved")
    if os.getenv("THOR_UPLOAD_ENABLED", "0") == "1":
        try:
            from .services.thor_uploader import get_thor_uploader

            await get_thor_uploader().shutdown()  # saves the queue for the next boot
        except Exception:
            _log.exception("%s uploader shutdown failed", site().gpu_host_name)
    if getattr(app.state, "obstacle_monitor", None):
        await app.state.obstacle_monitor.stop()
        NavigationService.get_instance().attach_obstacle_guard(None)
    set_safety_event_handler(None)
    if getattr(app.state, "gps_deg_monitor", None):
        await app.state.gps_deg_monitor.stop()
    if getattr(app.state, "halow_link", None):
        await app.state.halow_link.stop()
    halow_router.bind_halow_link_service(None)
    controller_link_report.bind_halow_link_service(None)
    # Watchdog before its heartbeat sources (actuation self-check, tilt monitor), or it
    # could time out and latch on the way down.
    try:
        await stop_tractor_safety(get_tractor_service(), app.state.tractor_safety)
    except Exception:
        _log.exception("Stopping the tractor safety wiring failed")
    try:
        await get_schedule_runner().stop()
    except Exception:
        _log.exception("Schedule runner stop failed")
    try:
        await get_history_recorder().stop()
    except Exception:
        _log.exception("Job history recorder stop failed")
    try:
        await get_teach_service().shutdown()
    except Exception:
        _log.exception("Teach service stop failed")
    await websocket_hub.stop_telemetry_loop()
    try:
        await get_controller_link_service().stop()
    except Exception:
        _log.exception("Controller link stop failed")
    try:
        await get_peer_detector_service().stop()
    except Exception:
        _log.exception("Alta NPU detection receiver stop failed")
    try:
        await get_cutline_service().stop()
    except Exception:
        _log.exception("Alta cut-line receiver stop failed")
    if is_simulation_mode():
        try:
            await camera_service.shutdown()
        except Exception:
            pass
    heartbeat.cancel()
    gc.unfreeze()
    observability.finish_writing()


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

# Middleware order, innermost first: global limit -> input validation -> security -> API key ->
# correlation -> sanitization -> body limit. The body limit is added LAST, so it is the OUTERMOST
# layer: every request body is bounded (413/408) before any middleware or route can buffer it; the
# E-stop POSTs pass through it capped, never refused (middleware/body_limit.py).
register_global_rate_limiter(app)
register_input_validation_middleware(app, body_limit=False)
register_security_middleware(app)
register_api_key_auth_middleware(app)
register_correlation_middleware(app)
register_sanitization_middleware(app)
register_body_limit_middleware(app)

app.include_router(rest_router, prefix="/api/v2")
app.include_router(auth_router.router, prefix="/api/v2")
app.include_router(telemetry_router.router, prefix="/api/v2")
app.include_router(sensors_router.router, prefix="/api/v2")
app.include_router(maintenance_router.router, prefix="/api/v2")
app.include_router(recording_router.router, prefix="/api/v2/recording", tags=["recording"])
app.include_router(camera_router.router, prefix="/api/v2/camera", tags=["camera"])
app.include_router(ai_control_router.router, prefix="/api/v2/ai", tags=["ai"])
app.include_router(thor_router.router, prefix="/api/v2/thor", tags=["thor"])
app.include_router(maps_router.router, prefix="/api/v2", tags=["maps"])
app.include_router(map_imagery_router.router, prefix="/api/v2", tags=["maps"])
app.include_router(autonomy_router.router, prefix="/api/v2", tags=["autonomy"])
app.include_router(tractor_router.router, prefix="/api/v2", tags=["tractor"])
app.include_router(controllers_router.router, prefix="/api/v2", tags=["controllers"])
app.include_router(capture_router.router, prefix="/api/v2", tags=["capture"])
app.include_router(halow_router.router, prefix="/api/v2", tags=["halow"])
app.include_router(rtk_base_router.router, prefix="/api/v2", tags=["rtk"])
app.include_router(settings_router.router, prefix="/api/v2", tags=["settings"])
app.include_router(teach_router.router, prefix="/api/v2", tags=["teach"])
app.include_router(weather_router.router, prefix="/api/v2", tags=["weather"])
app.include_router(planning_router.router, prefix="/api/v2", tags=["planning"])
app.include_router(schedules_router.router, prefix="/api/v2", tags=["schedules"])
app.include_router(history_router.router, prefix="/api/v2", tags=["history"])
app.include_router(coverage_router.router, prefix="/api/v2", tags=["coverage"])
app.include_router(diagnostics_router.router, prefix="/api/v2", tags=["diagnostics"])
app.include_router(ops_router.router, prefix="/api/v2/ops", tags=["ops"])
app.include_router(rest_legacy_router)
app.include_router(metrics_router)
app.include_router(status_router)
app.include_router(navigation_router)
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
