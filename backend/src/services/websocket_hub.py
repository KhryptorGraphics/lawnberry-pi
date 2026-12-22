import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from fastapi import WebSocket
from fastapi.encoders import jsonable_encoder

from ..core.simulation import is_simulation_mode
from ..core.ws_policy import SEND_TIMEOUT_S
from ..models.hardware_config import GPSType
from ..models.sensor_data import GpsMode
from ..services.ntrip_client import NtripForwarder
from ..services.weather_service import weather_service
from .websocket_telemetry import (  # noqa: F401  (re-exported: public import paths unchanged)
    POSITION_TRUST_KEYS,
    TelemetryMixin,
    _battery_freshness,
    _heading_block,
    _motor_status,
)
from .websocket_topics import CONTROLLERS_TOPIC_PERIOD_S, TopicsMixin  # noqa: F401

logger = logging.getLogger(__name__)

# Shared mutable state (safety flags, remote-access settings) lives in
# backend.src.core.globals to avoid circular imports between rest.py and this hub.


class WebSocketHub(TopicsMixin, TelemetryMixin):
    """Client connections, topic subscriptions and the telemetry loop.

    The telemetry snapshot (``websocket_telemetry.TelemetryMixin``) and its per-topic
    broadcasts (``websocket_topics.TopicsMixin``) live in their own modules.
    """

    def __init__(self):
        self.clients: dict[str, WebSocket] = {}
        self.subscriptions: dict[str, set[str]] = {}  # topic -> client_ids
        self.telemetry_cadence_hz = 5.0
        self._telemetry_task: asyncio.Task | None = None
        # Hardware integration
        self._sensor_manager = None  # lazy init to avoid hardware deps on CI
        self._gps_warm_done = False
        # One shared, single-flight telemetry sample for every reader that needs "the latest"
        # (``current_telemetry``); the telemetry loop reads under the same lock (HW-06).
        self._telemetry_cache: tuple[float, dict] | None = None
        self._telemetry_lock = asyncio.Lock()
        # Background closes of dropped slow clients (kept so the tasks are not garbage collected)
        self._closing: set[asyncio.Task] = set()
        # Optional link back to FastAPI app state so other endpoints can reuse services
        self._app_state: Any | None = None
        # Prevent concurrent calibration runs
        self._calibration_lock = asyncio.Lock()
        # Optional NTRIP bridge for RTK corrections
        self._ntrip_forwarder: NtripForwarder | None = None
        # Simulation helpers for deterministic synthetic telemetry
        self._sim_cycle: int = 0
        # telemetry.controllers has its own period, independent of the client cadence
        self._controllers_due: float = 0.0  # monotonic time of the next send

    def bind_app_state(self, state: Any) -> None:
        """Expose app.state to the hub so lazily-created services can be shared."""
        self._app_state = state
        if state is not None:
            try:
                state.websocket_hub = self
            except Exception:
                pass

    async def _ensure_sensor_manager(self):
        """Lazy-create the SensorManager with appropriate GPS configuration."""
        if self._sensor_manager is not None:
            return self._sensor_manager

        from ..services.sensor_manager import SensorManager  # type: ignore

        gps_mode = GpsMode.NEO8M_UART
        ntrip_enabled = False

        hw_cfg = None
        if self._app_state is not None:
            try:
                hw_cfg = getattr(self._app_state, "hardware_config", None)
            except Exception:
                hw_cfg = None
        if hw_cfg is None:
            # Defensive fallback: app.state may not carry hardware_config (a
            # standalone/background hub, or a lifespan that didn't populate it).
            # Load it directly so an RTK-configured mower never silently runs in
            # the non-RTK NEO8M default — that default picks the wrong serial
            # baud for an LC29H/F9P and yields no GPS fix (blank GPS tiles).
            try:
                from ..core.config_loader import ConfigLoader

                hw_cfg, _ = ConfigLoader(
                    config_dir=os.environ.get("LAWNBERRY_CONFIG_DIR") or None
                ).load()
            except Exception as exc:
                logger.warning("hardware_config fallback load failed: %s", exc)
                hw_cfg = None

        gps_type = getattr(hw_cfg, "gps_type", None) if hw_cfg is not None else None
        if gps_type in {GPSType.ZED_F9P_USB, GPSType.ZED_F9P_UART}:
            gps_mode = GpsMode.F9P_USB if gps_type == GPSType.ZED_F9P_USB else GpsMode.F9P_UART
            ntrip_enabled = bool(getattr(hw_cfg, "gps_ntrip_enabled", False))
        elif gps_type == GPSType.LC29H_DA:
            gps_mode = GpsMode.LC29H_UART
            ntrip_enabled = bool(getattr(hw_cfg, "gps_ntrip_enabled", False))

        # Hint GPS device if a common device node is present
        try:
            if not os.environ.get("GPS_DEVICE"):
                candidates = [
                    "/dev/ttyACM1",
                    "/dev/ttyACM0",
                    "/dev/ttyAMA0",
                    "/dev/ttyUSB0",
                ]
                for candidate in candidates:
                    if os.path.exists(candidate):
                        os.environ["GPS_DEVICE"] = candidate
                        break
        except Exception:
            pass

        logger.info(
            "Initializing SensorManager with GPS mode %s (NTRIP %s)",
            gps_mode.value,
            "enabled" if ntrip_enabled else "disabled",
        )

        # Extract the typed ToF, INA3221 and BME280 configuration from app.state.hardware_config
        tof_cfg: dict | None = None
        power_cfg: dict | None = None
        env_cfg: dict | None = None
        if self._app_state and getattr(self._app_state, "hardware_config", None):
            try:
                hwc = self._app_state.hardware_config
                tc = getattr(hwc, "tof_config", None)
                if tc is not None:
                    # Convert to dict for SensorManager
                    tof_cfg = tc.model_dump()
                power_cfg = {}
                pc = getattr(hwc, "ina3221_config", None)
                if pc is not None:
                    power_cfg["ina3221"] = pc.model_dump(exclude_none=True)
                if not power_cfg:
                    power_cfg = None
                bc = getattr(hwc, "bme280_config", None)
                if bc is not None:
                    env_cfg = bc.model_dump(exclude_none=True)
            except Exception:
                tof_cfg = None
                power_cfg = None
                env_cfg = None

        camera_cfg = getattr(hw_cfg, "camera", None) if hw_cfg is not None else None
        stereo_entry = getattr(camera_cfg, "stereo", None)
        stereo_cfg = (
            stereo_entry.model_dump(exclude_none=True) if stereo_entry is not None else None
        )

        # The IMU transport/device/mounting: HardwareConfig does not carry the section.
        imu_cfg: dict | None = None
        try:
            from ..drivers.sensors.bno085_driver import load_imu_config

            imu_cfg = load_imu_config()
        except Exception as exc:
            logger.warning("IMU configuration could not be loaded: %s", exc)

        self._sensor_manager = SensorManager(
            gps_mode=gps_mode,
            tof_config=tof_cfg,
            power_config=power_cfg,
            stereo_config=stereo_cfg,
            imu_config=imu_cfg,
            env_config=env_cfg,
        )
        await self._sensor_manager.initialize()
        if ntrip_enabled:
            await self._ensure_ntrip_forwarder(gps_mode)
        if self._app_state is not None:
            try:
                self._app_state.sensor_manager = self._sensor_manager
            except Exception:
                pass
        return self._sensor_manager

    async def _ensure_ntrip_forwarder(self, gps_mode: GpsMode) -> None:
        """Start the NTRIP client when hardware requests RTK corrections."""
        if self._ntrip_forwarder is not None:
            return
        if is_simulation_mode():
            return
        forwarder = NtripForwarder.from_environment(gps_mode=gps_mode)
        if forwarder is None:
            logger.warning(
                "NTRIP forwarding requested but configuration is incomplete; set NTRIP_* env vars"
            )
            return
        try:
            await forwarder.start()
        except Exception as exc:
            logger.error("Failed to start NTRIP forwarder: %s", exc)
            return
        self._ntrip_forwarder = forwarder

    async def connect(self, websocket: WebSocket, client_id: str):
        subprotocol = None
        header_value = None
        try:
            headers = getattr(websocket, "headers", None)
            if headers is not None:
                getter = getattr(headers, "get", None)
                if callable(getter):
                    value = getter("sec-websocket-protocol")
                    if inspect.isawaitable(value):
                        value = await value
                    header_value = value
                elif isinstance(headers, Mapping):
                    header_value = headers.get("sec-websocket-protocol")
        except Exception:
            header_value = None
        if header_value:
            protocols = [token.strip() for token in str(header_value).split(",") if token.strip()]
            if protocols:
                subprotocol = protocols[0]

        await websocket.accept(subprotocol=subprotocol)
        self.clients[client_id] = websocket
        await websocket.send_text(
            json.dumps(
                {
                    "event": "connection.established",
                    "client_id": client_id,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
        )

    def disconnect(self, client_id: str):
        if client_id in self.clients:
            del self.clients[client_id]
        # Remove from all subscriptions
        for _topic, subscribers in self.subscriptions.items():
            subscribers.discard(client_id)

    async def subscribe(self, client_id: str, topic: str):
        if topic not in self.subscriptions:
            self.subscriptions[topic] = set()
        self.subscriptions[topic].add(client_id)

        # Send confirmation
        if client_id in self.clients:
            await self.clients[client_id].send_text(
                json.dumps(
                    {
                        "event": "subscription.confirmed",
                        "topic": topic,
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
            )

    async def unsubscribe(self, client_id: str, topic: str):
        if topic in self.subscriptions:
            self.subscriptions[topic].discard(client_id)

        # Send confirmation
        if client_id in self.clients:
            await self.clients[client_id].send_text(
                json.dumps(
                    {
                        "event": "unsubscription.confirmed",
                        "topic": topic,
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
            )

    async def set_cadence(self, client_id: str, cadence_hz: float):
        # R1: the floor is 5 Hz, not 1. A dashboard that asks for 1 Hz must not slow the
        # state the operator watches (the controllers topic has its own 5 Hz period).
        cadence_hz = max(5.0, min(10.0, cadence_hz))
        self.telemetry_cadence_hz = cadence_hz

        # Send confirmation
        if client_id in self.clients:
            await self.clients[client_id].send_text(
                json.dumps(
                    {
                        "event": "cadence.updated",
                        "cadence_hz": cadence_hz,
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                )
            )

    async def broadcast_to_topic(self, topic: str, data: dict):
        if topic not in self.subscriptions:
            return

        # Use FastAPI's encoder to safely handle datetimes and Pydantic models
        payload = {
            "event": "telemetry.data",
            "topic": topic,
            "timestamp": datetime.now(UTC).isoformat(),
            "data": data,
        }
        message = json.dumps(jsonable_encoder(payload), default=str)
        # A snapshot: a client that (un)subscribes or disconnects while a send is awaited must
        # not change the set being iterated ("Set changed size during iteration").
        await self._fan_out(list(self.subscriptions.get(topic, ())), message)

    async def broadcast(self, message: Any) -> None:
        """Send a message to every connected client, regardless of topic.

        Accepts a pre-serialized string or any JSON-serializable object.
        """
        if not isinstance(message, str):
            message = json.dumps(jsonable_encoder(message), default=str)
        await self._fan_out(list(self.clients), message)

    def _close_in_background(self, websocket: WebSocket) -> None:
        async def close() -> None:
            try:
                async with asyncio.timeout(1.0):
                    await websocket.close(code=1013)  # try again later
            except Exception:
                pass

        task = asyncio.get_running_loop().create_task(close())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def _send(self, client_id: str, websocket: WebSocket, message: str) -> bool:
        """Send one frame; ``False`` (and the socket is closed) when the client is not taking it.

        Bounded by ``SEND_TIMEOUT_S``: the fan-out awaits every client, so one client that stops
        reading (a full TCP window) would otherwise stall the telemetry of all the others.
        """
        try:
            async with asyncio.timeout(SEND_TIMEOUT_S):
                await websocket.send_text(message)
            return True
        except TimeoutError:
            logger.warning(
                "WebSocket client %s dropped: a frame was not accepted within %.1f s",
                client_id,
                SEND_TIMEOUT_S,
            )
            self._close_in_background(websocket)
        except Exception:
            pass
        return False

    async def _fan_out(self, client_ids: list[str], message: str) -> None:
        """Send ``message`` to every listed connected client concurrently; drop those that fail."""
        targets = [(cid, self.clients[cid]) for cid in client_ids if cid in self.clients]
        if not targets:
            return
        results = await asyncio.gather(*(self._send(cid, ws, message) for cid, ws in targets))
        for (client_id, websocket), delivered in zip(targets, results, strict=True):
            # Only the socket that failed: a client that reconnected under the same id meanwhile
            # keeps its new socket.
            if not delivered and self.clients.get(client_id) is websocket:
                self.disconnect(client_id)

    async def start_telemetry_loop(self):
        if self._telemetry_task is not None:
            return
        self._telemetry_task = asyncio.create_task(self._telemetry_loop())
        self._start_navigation_feed()

    def _start_navigation_feed(self) -> None:
        """Feed navigation at its own fixed rate (``nav_feed_hz``), whatever cadence a
        telemetry client asked for with ``set_cadence``. Reads only the GPS and IMU
        latest-sample caches of the manager the telemetry loop built; until that exists
        the feed reads nothing. Never fatal: telemetry runs without it."""
        try:
            from .navigation_feed import read_nav_sample
            from .navigation_service import NavigationService

            async def read():
                manager = self._sensor_manager
                if manager is None or not getattr(manager, "initialized", False):
                    return None
                return await read_nav_sample(manager)

            NavigationService.get_instance().start_sensor_feed(read)
        except Exception as exc:
            logger.warning("Navigation sensor feed not started: %s", exc)

    async def stop_telemetry_loop(self):
        try:
            from .navigation_service import NavigationService

            await NavigationService.get_instance().stop_sensor_feed()
        except Exception as exc:
            logger.debug("Navigation sensor feed stop failed: %s", exc)
        if self._telemetry_task:
            self._telemetry_task.cancel()
            try:
                await self._telemetry_task
            except asyncio.CancelledError:
                pass
            self._telemetry_task = None

    async def current_telemetry(self, max_age_s: float = 0.5) -> dict:
        """The latest telemetry sample, at most ``max_age_s`` old; one sensor read for all readers.

        For every reader that needs "the latest" (the ``/api/v2/ws/status`` socket, the dashboard
        route): concurrent callers wait for the single read in flight (single flight) instead of
        starting their own, and the telemetry loop's own samples count too (HW-06).
        """
        cached = self._telemetry_cache
        if cached is not None and time.monotonic() - cached[0] <= max_age_s:
            return cached[1]
        async with self._telemetry_lock:
            cached = self._telemetry_cache
            if cached is not None and time.monotonic() - cached[0] <= max_age_s:
                return cached[1]
            sample = await self._generate_telemetry()
            self._telemetry_cache = (time.monotonic(), sample)
            return sample

    async def _telemetry_loop(self):
        while True:
            try:
                # The reader lock of ``current_telemetry`` too: one sensor read at a time, whoever
                # asks (the I2C and serial drivers are not built for overlapping callers). A reader
                # that arrives mid-read waits here and then takes this very sample from the cache.
                async with self._telemetry_lock:
                    telemetry_data = await self._generate_telemetry()
                    self._telemetry_cache = (time.monotonic(), telemetry_data)
                # Broadcast to topic-specific channels immediately
                await self._broadcast_telemetry_topics(telemetry_data)

                # Wait based on cadence
                await asyncio.sleep(1.0 / self.telemetry_cadence_hz)

            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(1.0)


# Global WebSocket hub instance
websocket_hub = WebSocketHub()
weather_service.register_sensor_manager(lambda: websocket_hub._sensor_manager)
