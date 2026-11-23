import asyncio
import inspect
import json
import logging
import math
import os
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from fastapi import WebSocket
from fastapi.encoders import jsonable_encoder

from ..core.system_metrics import performance_payload, uptime_seconds, wireless_signal
from ..models.hardware_config import GPSType
from ..models.sensor_data import GpsMode
from ..services.ntrip_client import NtripForwarder
from ..services.remote_access_service import (
    STATUS_PATH as REMOTE_ACCESS_STATUS_PATH,
)
from ..services.remote_access_service import (
    RemoteAccessService,
    RemoteAccessStatus,
)
from ..services.weather_service import weather_service

# Shared mutable state (safety flags, remote-access settings) lives in
# backend.src.core.globals to avoid circular imports between rest.py and this hub.

logger = logging.getLogger(__name__)


# Period of the telemetry.controllers topic. The failover design keeps dashboard
# updates at about 1 Hz, apart from the 5 Hz peer heartbeat.
CONTROLLERS_TOPIC_PERIOD_S = 1.0


class WebSocketHub:
    def __init__(self):
        self.clients: dict[str, WebSocket] = {}
        self.subscriptions: dict[str, set[str]] = {}  # topic -> client_ids
        self.telemetry_cadence_hz = 5.0
        self._telemetry_task: asyncio.Task | None = None
        # Hardware integration
        self._sensor_manager = None  # lazy init to avoid hardware deps on CI
        self._gps_warm_done = False
        # Cache last known position to smooth fields missing on alternating NMEA sentences
        self._last_position: dict[str, Any] = {}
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

        # Extract typed ToF configuration from app.state.hardware_config
        tof_cfg: dict | None = None
        power_cfg: dict | None = None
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
            except Exception:
                tof_cfg = None
                power_cfg = None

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
            imu_config=imu_cfg,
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
        if os.getenv("SIM_MODE", "0") == "1":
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
        # Clamp cadence between 1-10 Hz
        cadence_hz = max(1.0, min(10.0, cadence_hz))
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

        disconnected_clients = []
        for client_id in self.subscriptions[topic]:
            if client_id in self.clients:
                try:
                    await self.clients[client_id].send_text(message)
                except Exception:
                    disconnected_clients.append(client_id)

        # Clean up disconnected clients
        for client_id in disconnected_clients:
            self.disconnect(client_id)

    async def broadcast(self, message: Any) -> None:
        """Send a message to every connected client, regardless of topic.

        Accepts a pre-serialized string or any JSON-serializable object.
        """
        if not isinstance(message, str):
            message = json.dumps(jsonable_encoder(message), default=str)

        disconnected_clients = []
        for client_id, client in list(self.clients.items()):
            try:
                await client.send_text(message)
            except Exception:
                disconnected_clients.append(client_id)

        for client_id in disconnected_clients:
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

    async def _telemetry_loop(self):
        while True:
            try:
                telemetry_data = await self._generate_telemetry()
                # Broadcast to topic-specific channels immediately
                await self._broadcast_telemetry_topics(telemetry_data)

                # Wait based on cadence
                await asyncio.sleep(1.0 / self.telemetry_cadence_hz)

            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(1.0)

    async def _broadcast_telemetry_topics(self, telemetry_data: dict):
        """Broadcast telemetry data to appropriate topics."""
        # Extract data for specific topics
        if "battery" in telemetry_data or "power" in telemetry_data:
            power_payload = (
                telemetry_data.get("power")
                if isinstance(telemetry_data.get("power"), dict)
                else None
            )
            message: dict[str, Any] = {
                "source": telemetry_data.get("source", "unknown"),
            }
            battery_block = (
                telemetry_data.get("battery")
                if isinstance(telemetry_data.get("battery"), dict)
                else None
            )
            if battery_block is not None:
                # We'll enrich this after we know power payload details
                message["battery"] = dict(battery_block)
            if power_payload is not None:
                # Work on a shallow copy to avoid mutating shared state
                pp = dict(power_payload)
                message["power"] = pp
                # Battery metrics (augment battery block and provide default if absent)
                battery_voltage = power_payload.get("battery_voltage")
                battery_current = power_payload.get("battery_current")
                battery_power = power_payload.get("battery_power")
                # Charging state derived from current direction when available
                charging_state = None
                try:
                    if isinstance(battery_current, (int, float)):
                        if battery_current > 0.05:
                            charging_state = "charging"
                        elif battery_current < -0.05:
                            charging_state = "discharging"
                        else:
                            charging_state = "idle"
                except Exception:
                    charging_state = None

                if "battery" not in message:
                    message["battery"] = {}
                if battery_voltage is not None:
                    message["battery"].setdefault("voltage", battery_voltage)
                if battery_current is not None:
                    message["battery"]["current"] = battery_current
                if battery_power is not None:
                    message["battery"]["power"] = battery_power
                if charging_state is not None:
                    message["battery"]["charging_state"] = charging_state

                timestamp = pp.get("timestamp")
                if timestamp is not None:
                    message["timestamp"] = timestamp
            await self.broadcast_to_topic("telemetry.power", message)

        if "position" in telemetry_data:
            # Ensure shallow copy to avoid mutation races
            pos = telemetry_data.get("position") or {}
            # Merge with last known values to avoid transient None for fields (e.g., altitude/accuracy)  # noqa: E501
            cached = self._last_position
            # Only a live fix may be topped up from the cache: refilling the latitude and
            # longitude of a stale or missing fix would publish an old position as current.
            live = (
                isinstance(pos, dict) and pos.get("latitude") is not None and not pos.get("stale")
            )

            def _merge_field(key: str):
                v = pos.get(key) if isinstance(pos, dict) else None
                # The fix type and its accuracy describe THIS fix: a fix that has dropped
                # from RTK to single-point has no accuracy, and must not show the last
                # RTK figure. Unknown stays unknown (null), never 0 and never a stale value.
                if key in ("accuracy", "rtk_status"):
                    return v
                return v if v is not None or not live else cached.get(key)

            merged = {
                "latitude": _merge_field("latitude"),
                "longitude": _merge_field("longitude"),
                "altitude": _merge_field("altitude"),
                "accuracy": _merge_field("accuracy"),
                "gps_mode": _merge_field("gps_mode"),
                "hdop": _merge_field("hdop"),
                "speed": _merge_field("speed"),
                "rtk_status": _merge_field("rtk_status"),
                "satellites": _merge_field("satellites"),
                **{k: pos.get(k) if isinstance(pos, dict) else None for k in POSITION_TRUST_KEYS},
            }
            # Update cache with any newly provided non-None values of a live fix
            if live:
                for k, v in merged.items():
                    if v is not None and k not in POSITION_TRUST_KEYS:
                        self._last_position[k] = v
            else:
                self._last_position.clear()
            nav_payload = {
                "position": merged,
                "source": telemetry_data.get("source", "unknown"),
            }
            speed_val = merged.get("speed")
            if isinstance(speed_val, (int, float)):
                nav_payload["speed_mps"] = speed_val
            accuracy_val = merged.get("accuracy")
            if isinstance(accuracy_val, (int, float)):
                nav_payload["accuracy_m"] = accuracy_val
            hdop_val = merged.get("hdop")
            if isinstance(hdop_val, (int, float)):
                nav_payload["hdop"] = hdop_val
            await self.broadcast_to_topic("telemetry.navigation", nav_payload)

        if "imu" in telemetry_data:
            await self.broadcast_to_topic(
                "telemetry.sensors",
                {"imu": telemetry_data["imu"], "source": telemetry_data.get("source", "unknown")},
            )

        if "environmental" in telemetry_data:
            await self.broadcast_to_topic(
                "telemetry.environmental",
                {
                    "environmental": telemetry_data["environmental"],
                    "source": telemetry_data.get("source", "unknown"),
                },
            )

        if "tof" in telemetry_data:
            await self.broadcast_to_topic(
                "telemetry.tof",
                {"tof": telemetry_data["tof"], "source": telemetry_data.get("source", "unknown")},
            )

        if "stereo_camera" in telemetry_data:
            await self.broadcast_to_topic(
                "telemetry.stereo_camera",
                {
                    "stereo_camera": telemetry_data["stereo_camera"],
                    "source": telemetry_data.get("source", "unknown"),
                },
            )

        if "motor_status" in telemetry_data:
            await self.broadcast_to_topic(
                "telemetry.motors",
                {
                    "motor_status": telemetry_data["motor_status"],
                    "source": telemetry_data.get("source", "unknown"),
                },
            )

        # System status
        system_data = {
            "safety_state": telemetry_data.get("safety_state", "unknown"),
            "uptime_seconds": telemetry_data.get("uptime_seconds", 0),
            "source": telemetry_data.get("source", "unknown"),
        }
        await self.broadcast_to_topic("telemetry.system", system_data)
        await self.broadcast_to_topic("system.health", system_data)

        # Legacy support: broadcast full data to general telemetry topic
        await self.broadcast_to_topic("telemetry/updates", telemetry_data)

        # Additional topics (hardware when available, otherwise simulated)
        await self._broadcast_additional_topics(telemetry_data)

    async def _broadcast_additional_topics(self, telemetry_data: dict | None = None):
        """Broadcast supplemental topics, preferring hardware readings when present."""
        weather_data: dict[str, Any] | None = None
        env = (telemetry_data or {}).get("environmental") if telemetry_data else None

        if isinstance(env, dict) and any(
            env.get(key) is not None
            for key in ("temperature_c", "humidity_percent", "pressure_hpa")
        ):
            weather_data = {
                "temperature_c": env.get("temperature_c"),
                "humidity_percent": env.get("humidity_percent"),
                "pressure_hpa": env.get("pressure_hpa"),
                "altitude_m": env.get("altitude_m"),
                "wind_speed_ms": None,
                "precipitation_mm": None,
                "source": (
                    telemetry_data.get("source", "hardware") if telemetry_data else "hardware"
                ),
            }

        if weather_data is None and self._sensor_manager is not None:
            env_iface = getattr(self._sensor_manager, "environmental", None)
            if env_iface is not None:
                try:
                    reading = await env_iface.read_environmental()
                except Exception:
                    reading = None
                if reading is not None:
                    weather_data = {
                        "temperature_c": getattr(reading, "temperature", None),
                        "humidity_percent": getattr(reading, "humidity", None),
                        "pressure_hpa": getattr(reading, "pressure", None),
                        "altitude_m": getattr(reading, "altitude", None),
                        "wind_speed_ms": None,
                        "precipitation_mm": None,
                        "source": "hardware",
                    }

        if weather_data is None:
            try:
                snapshot = await weather_service.get_current_async()
            except Exception:
                snapshot = None
            if snapshot and any(
                snapshot.get(key) is not None
                for key in ("temperature_c", "humidity_percent", "pressure_hpa")
            ):
                weather_data = {
                    "temperature_c": snapshot.get("temperature_c"),
                    "humidity_percent": snapshot.get("humidity_percent"),
                    "pressure_hpa": snapshot.get("pressure_hpa"),
                    "altitude_m": snapshot.get("altitude_m"),
                    "wind_speed_ms": (
                        snapshot.get("wind_speed_ms")
                        if snapshot.get("wind_speed_ms") is not None
                        else None
                    ),
                    "precipitation_mm": (
                        snapshot.get("precipitation_mm")
                        if snapshot.get("precipitation_mm") is not None
                        else None
                    ),
                    "source": snapshot.get("source", "simulated"),
                }

        if weather_data is None:
            weather_data = {
                "temperature_c": None,
                "humidity_percent": None,
                "pressure_hpa": None,
                "altitude_m": None,
                "wind_speed_ms": None,
                "precipitation_mm": None,
                "source": "unavailable",
            }

        await self.broadcast_to_topic("telemetry.weather", weather_data)

        # Job status — real mowing-job progress derived from the active mission
        # (idle payload when nothing is running), replacing the former random
        # stub. See mission_service.build_jobs_progress_payload.
        from ..services.mission_service import (
            build_jobs_progress_payload,
            current_mission_service,
        )

        try:
            job_data = await build_jobs_progress_payload(current_mission_service())
        except Exception:
            # Telemetry must never break on job-progress derivation.
            job_data = {
                "current_job": "",
                "progress_percent": 0.0,
                "remaining_time_min": 0,
                "status": "idle",
                "source": "idle",
            }
        await self.broadcast_to_topic("jobs.progress", job_data)

        # Tractor platform state — broadcast unconditionally like every other
        # topic here; the frontend decides relevance via TractorState.enabled.
        from ..services.tractor_service import get_tractor_service

        try:
            tractor_state = get_tractor_service().get_state().model_dump(mode="json")
            tractor_data: dict[str, Any] = {"tractor": tractor_state, "source": "hardware"}
        except Exception:
            # Telemetry must never break on tractor-state derivation.
            tractor_data = {"tractor": None, "source": "unavailable"}
        await self.broadcast_to_topic("telemetry.tractor", tractor_data)

        # Controller status (peer heartbeat, failover state; observe-only). Sent
        # about once a second whatever the telemetry cadence is; the payload is
        # the body of GET /api/v2/controllers.
        now = time.monotonic()
        if now >= self._controllers_due:
            # Keep the phase so the average stays at the period; restart it after a stall.
            late = now - self._controllers_due > CONTROLLERS_TOPIC_PERIOD_S
            self._controllers_due = (
                now if late else self._controllers_due
            ) + CONTROLLERS_TOPIC_PERIOD_S
            from ..services.controller_link_service import get_controller_link_service

            try:
                controllers = get_controller_link_service().status().model_dump(mode="json")
                await self.broadcast_to_topic("telemetry.controllers", controllers)
            except Exception:
                # Telemetry must never break on controller-status derivation.
                logger.debug("telemetry.controllers skipped", exc_info=True)

        # System performance: real host readings, null where one cannot be read.
        await self.broadcast_to_topic("system.performance", performance_payload())

        # Connectivity status. Load the remote-access settings from disk on
        # demand so the hub stays decoupled from request-scoped globals.
        from ..services.remote_access_service import CONFIG_PATH as REMOTE_ACCESS_CONFIG_PATH

        try:
            _remote_access_settings = RemoteAccessService.load_config_from_disk(
                REMOTE_ACCESS_CONFIG_PATH
            )
        except Exception:
            # Fallback
            from ..models.remote_access_config import RemoteAccessConfig

            _remote_access_settings = RemoteAccessConfig()

        try:
            ra_status = RemoteAccessService.load_status_from_disk(
                REMOTE_ACCESS_STATUS_PATH,
                configured_provider=_remote_access_settings.provider,
                enabled=_remote_access_settings.enabled,
            )
        except Exception:  # pragma: no cover - defensive
            ra_status = RemoteAccessStatus(
                provider=_remote_access_settings.provider,
                configured_provider=_remote_access_settings.provider,
                enabled=_remote_access_settings.enabled,
                active=False,
                message="unavailable",
            )
        wifi_iface, wifi_dbm = wireless_signal()
        conn_data = {
            # dBm of the first wireless interface the kernel reports, else null.
            "wifi_interface": wifi_iface,
            "wifi_signal_strength": wifi_dbm,
            # Nothing in the backend measures these: null means "not measured".
            "internet_connected": None,
            "mqtt_connected": None,
            "remote_access_active": ra_status.active,
            "remote_access_provider": ra_status.provider,
            "remote_access_url": ra_status.url,
            "remote_access_health": ra_status.health,
            "remote_access_message": ra_status.message,
            "source": "host",
            "simulated": False,
        }
        await self.broadcast_to_topic("system.connectivity", conn_data)

    async def _generate_telemetry(self) -> dict:
        """Generate telemetry from hardware when SIM_MODE=0, otherwise simulated.

        Safe on CI: imports and hardware init are lazy and wrapped in try/except.
        """
        sim_mode = os.getenv("SIM_MODE", "0") != "0"

        manager: Any | None = None
        try:
            manager = await self._ensure_sensor_manager()
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.warning("SensorManager initialization failed: %s", exc)
            manager = None

        # Access shared state for safety
        from ..core.globals import _safety_state

        if manager and getattr(manager, "initialized", False):
            try:
                # One-time warmup to allow GPS first fix to populate
                if not self._gps_warm_done:
                    try:
                        for _ in range(3):
                            warm = await manager.read_all_sensors()
                            if (
                                getattr(warm, "gps", None)
                                and getattr(warm.gps, "latitude", None) is not None
                            ):
                                break
                            await asyncio.sleep(0.2)
                    finally:
                        self._gps_warm_done = True

                data = await manager.read_all_sensors()
                try:
                    # Feed fresh sensor data into NavigationService for closed-loop control
                    from ..services.navigation_service import (
                        NavigationService as _NavSvc,
                    )  # local import to avoid cycles

                    nav = _NavSvc.get_instance()
                    await nav.update_navigation_state(data)
                except Exception as exc:
                    # Non-fatal: navigation state updates should not break telemetry
                    logger.debug("Navigation state update failed: %s", exc)
            except Exception as exc:
                logger.warning("SensorManager telemetry read failed: %s", exc)
            else:
                battery_pct = None
                batt_v = None
                if data.power and data.power.battery_voltage is not None:
                    batt_v = float(data.power.battery_voltage)
                    estimate = None
                    try:
                        estimate = manager._estimate_battery_soc(batt_v)
                    except Exception:
                        estimate = None
                    if estimate is None:
                        estimate = max(0.0, min(100.0, (batt_v - 11.0) / (13.0 - 11.0) * 100.0))
                    # If the battery is actively charging, avoid pegging at 100% just due to surface charge  # noqa: E501
                    batt_cur = getattr(data.power, "battery_current", None)
                    if isinstance(batt_cur, (int, float)) and batt_cur > 0.05:
                        battery_pct = float(min(99.0, estimate))
                    else:
                        battery_pct = float(estimate)

                pos = data.gps
                imu = data.imu
                speed_mps = getattr(pos, "speed", None) if pos else None
                accuracy_m = getattr(pos, "accuracy", None) if pos else None
                # No accuracy stays null ("unknown"): HDOP is a multiplier, not metres, and
                # the driver no longer derives one from it (accuracy_source says what it is).
                hdop = getattr(pos, "hdop", None) if pos else None

                # GPS: fresh / stale / unavailable and the age of the fix. A stale fix
                # is not in ``pos`` at all (the position reads null), only its age is.
                try:
                    gps_fix = manager.gps.fix_status()
                except Exception:
                    gps_fix = {"state": "unavailable", "age_s": None}
                # IMU: why there is no reading, when there is none.
                try:
                    imu_state = manager.imu.driver_status()
                except Exception:
                    imu_state = {"source": "unavailable", "detail": "IMU status unreadable"}

                cal_status = getattr(imu, "calibration_status", None)
                _cal_map = {
                    "fully_calibrated": 3,
                    "calibrated": 3,
                    "calibrating": 2,
                    "partial": 2,
                    "unknown": 1,
                    None: 0,
                }
                cal_score = _cal_map.get(cal_status, 1 if cal_status else 0)

                telemetry: dict[str, Any] = {
                    "source": "hardware",
                    "simulated": bool(sim_mode),
                    "battery": {
                        "percentage": battery_pct,
                        "voltage": batt_v,
                        **_battery_freshness(getattr(data, "power", None)),
                    },
                    "position": {
                        "latitude": getattr(pos, "latitude", None),
                        "longitude": getattr(pos, "longitude", None),
                        "altitude": getattr(pos, "altitude", None),
                        "accuracy": accuracy_m,
                        "accuracy_source": (getattr(pos, "accuracy_source", None) if pos else None)
                        or "unknown",
                        "gps_mode": getattr(pos, "mode", None) if pos else None,
                        "satellites": getattr(pos, "satellites", None) if pos else None,
                        "speed": speed_mps,
                        "rtk_status": getattr(pos, "rtk_status", None) if pos else None,
                        "hdop": hdop,
                        "fix_state": gps_fix.get("state"),
                        "age_s": gps_fix.get("age_s"),
                        "stale": gps_fix.get("state") == "stale",
                        **_heading_block(),
                    },
                    "imu": {
                        "roll": getattr(imu, "roll", None),
                        "pitch": getattr(imu, "pitch", None),
                        # A heading only. The BNO085's own yaw is not one (see
                        # heading_reference) and is reported as yaw_relative.
                        "yaw": getattr(imu, "yaw", None),
                        "yaw_relative": getattr(imu, "yaw_relative", None),
                        "heading_reference": getattr(imu, "heading_reference", None),
                        "source": imu_state.get("source") if imu is None else imu.source,
                        "detail": imu_state.get("detail") if imu is None else None,
                        "age_s": getattr(imu, "age_s", None),
                        "gyro_z": getattr(imu, "gyro_z", None),
                        "calibration": cal_score,
                        "calibration_status": cal_status,
                    },
                    "velocity": {
                        "linear": {"x": speed_mps, "y": None, "z": None},
                        "angular": {"x": None, "y": None, "z": getattr(imu, "gyro_z", None)},
                    },
                    "motor_status": _motor_status(),
                    "safety_state": (
                        "emergency_stop"
                        if _safety_state.get("emergency_stop_active", False)
                        else "nominal"
                    ),
                    "uptime_seconds": uptime_seconds(),
                }

                power = getattr(data, "power", None)
                if power is not None:
                    telemetry["power"] = {
                        "battery_voltage": getattr(power, "battery_voltage", None),
                        "battery_current": getattr(power, "battery_current", None),
                        "battery_power": getattr(power, "battery_power", None),
                        "timestamp": getattr(power, "timestamp", None),
                        # true = the INA3221 read failed; these are the last good values
                        "stale": bool(getattr(power, "stale", False)),
                        "age_s": telemetry["battery"]["age_s"],
                    }
                    if (
                        telemetry["battery"].get("voltage") is None
                        and getattr(power, "battery_voltage", None) is not None
                    ):
                        telemetry["battery"]["voltage"] = float(power.battery_voltage)
                    # Surface a charging_state hint for the UI
                    bc = getattr(power, "battery_current", None)
                    if isinstance(bc, (int, float)):
                        telemetry["battery"]["charging_state"] = (
                            "charging" if bc > 0.05 else ("discharging" if bc < -0.05 else "idle")
                        )

                env = getattr(data, "environmental", None)
                if env:
                    environmental_payload = {
                        "temperature_c": getattr(env, "temperature", None),
                        "humidity_percent": getattr(env, "humidity", None),
                        "pressure_hpa": getattr(env, "pressure", None),
                        "altitude_m": getattr(env, "altitude", None),
                    }
                    if any(v is not None for v in environmental_payload.values()):
                        telemetry["environmental"] = environmental_payload

                tof_left = getattr(data, "tof_left", None)
                tof_right = getattr(data, "tof_right", None)
                tof_payload: dict[str, Any] = {}
                if tof_left is not None:
                    tof_payload["left"] = {
                        "distance_mm": getattr(tof_left, "distance", None),
                        "range_status": getattr(tof_left, "range_status", None),
                        "signal_strength": getattr(tof_left, "signal_strength", None),
                    }
                if tof_right is not None:
                    tof_payload["right"] = {
                        "distance_mm": getattr(tof_right, "distance", None),
                        "range_status": getattr(tof_right, "range_status", None),
                        "signal_strength": getattr(tof_right, "signal_strength", None),
                    }
                if tof_payload:
                    telemetry["tof"] = tof_payload

                if "environmental" not in telemetry:
                    telemetry["environmental"] = {
                        "temperature_c": None,
                        "humidity_percent": None,
                        "pressure_hpa": None,
                        "altitude_m": None,
                    }
                if "tof" not in telemetry:
                    telemetry["tof"] = {
                        "left": {
                            "distance_mm": None,
                            "range_status": None,
                            "signal_strength": None,
                        },
                        "right": {
                            "distance_mm": None,
                            "range_status": None,
                            "signal_strength": None,
                        },
                    }

                # Stereo camera metadata (BEAD-051)
                stereo_iface = getattr(manager, "stereo_camera", None)
                if stereo_iface is not None:
                    try:
                        meta = await stereo_iface.capture_metadata()
                        telemetry["stereo_camera"] = {
                            "active": meta is not None,
                            "frame_count": meta.get("frame_count", 0) if meta else 0,
                            "width": meta.get("width", 0) if meta else 0,
                            "height": meta.get("height", 0) if meta else 0,
                            "status": str(getattr(stereo_iface, "status", "unknown")),
                        }
                    except Exception as exc:
                        logger.debug("Stereo camera metadata failed: %s", exc)
                        telemetry["stereo_camera"] = {
                            "active": False,
                            "frame_count": 0,
                            "width": 0,
                            "height": 0,
                            "status": "error",
                        }
                else:
                    telemetry["stereo_camera"] = {
                        "active": False,
                        "frame_count": 0,
                        "width": 0,
                        "height": 0,
                        "status": "offline",
                    }

                try:
                    from ..services import camera_ipc_client

                    result = await camera_ipc_client.send_command("get_status")
                    data = result.get("data") if result.get("status") == "success" else None
                    if data:
                        telemetry["camera"] = {
                            "active": data.get("is_active", False),
                            "mode": data.get("mode", "offline"),
                            "fps": data.get("statistics", {}).get("current_fps", 0.0),
                            "frame_count": data.get("statistics", {}).get("frames_captured", 0),
                            "client_count": data.get("client_count", 0),
                            "last_frame": data.get("last_frame_time"),
                        }
                    else:
                        telemetry["camera"] = {
                            "active": False,
                            "mode": "offline",
                            "fps": 0.0,
                            "frame_count": 0,
                            "client_count": 0,
                            "last_frame": None,
                        }
                except Exception:
                    telemetry["camera"] = {"active": False, "mode": "error"}

                return telemetry

        # No sensor manager. In SIM_MODE this is the synthetic feed (flagged);
        # on hardware the synthetic values are blanked further down.
        telemetry = {
            "source": "simulated",
            "simulated": True,
            "battery": {"percentage": None, "voltage": None, **_battery_freshness(None)},
            "position": {
                "latitude": None,
                "longitude": None,
                "accuracy": None,
                "accuracy_source": "unknown",
                "gps_mode": None,
                "hdop": None,
                "satellites": None,
                "rtk_status": None,
                "fix_state": "unavailable",  # no sensor manager: no GPS to ask
                "age_s": None,
                "stale": False,
                **_heading_block(),
            },
            "imu": {
                "roll": None,
                "pitch": None,
                "yaw": None,
                "gyro_z": None,
                "calibration": 0,
                "calibration_status": None,
            },
            "velocity": {
                "linear": {"x": None, "y": None, "z": None},
                "angular": {"x": None, "y": None, "z": None},
            },
            "motor_status": _motor_status(),
            "safety_state": (
                "emergency_stop" if _safety_state.get("emergency_stop_active", False) else "nominal"
            ),
            "uptime_seconds": uptime_seconds(),
        }
        telemetry["environmental"] = {
            "temperature_c": None,
            "humidity_percent": None,
            "pressure_hpa": None,
            "altitude_m": None,
        }
        cycle = self._sim_cycle
        self._sim_cycle = (self._sim_cycle + 1) % 10000
        left_distance = 1200 + 250 * math.sin(cycle / 6.0)
        right_distance = 1180 + 220 * math.cos((cycle + 3) / 5.0)
        left_status = "valid"
        right_status = "valid"
        if cycle % 24 == 12:
            left_distance = 160.0
            left_status = "obstacle"
        if cycle % 32 == 16:
            right_distance = 180.0
            right_status = "obstacle"
        telemetry["tof"] = {
            "left": {
                "distance_mm": round(left_distance, 1),
                "range_status": left_status,
                "signal_strength": 1400 + 100 * math.sin(cycle / 4.0),
            },
            "right": {
                "distance_mm": round(right_distance, 1),
                "range_status": right_status,
                "signal_strength": 1350 + 90 * math.cos(cycle / 4.0),
            },
        }

        # Simulated stereo camera data
        telemetry["stereo_camera"] = {
            "active": True,
            "frame_count": int(time.time() * 5) % 10000,  # ~5 FPS simulation
            "width": 2560,
            "height": 960,
            "status": "online",
        }

        # Add simulated camera data
        try:
            from ..services.camera_stream_service import camera_service

            if camera_service.stream and camera_service.stream.is_active:
                telemetry["camera"] = {
                    "active": True,
                    "mode": "streaming",
                    "fps": 15.0,
                    "frame_count": int(time.time() * 15) % 10000,  # Simulated counter
                    "client_count": len(camera_service.clients),
                    "last_frame": datetime.now(UTC).isoformat(),
                }
            else:
                telemetry["camera"] = {
                    "active": False,
                    "mode": "offline",
                    "fps": 0.0,
                    "frame_count": 0,
                    "client_count": 0,
                    "last_frame": None,
                }
        except Exception:
            telemetry["camera"] = {"active": False, "mode": "error"}

        if not sim_mode:
            # Sensors unavailable on hardware: never present synthetic readings as live.
            blank = {"distance_mm": None, "range_status": None, "signal_strength": None}
            telemetry.update(
                source="unavailable",
                simulated=False,
                tof={"left": dict(blank), "right": dict(blank)},
                stereo_camera={
                    "active": False,
                    "frame_count": None,
                    "width": None,
                    "height": None,
                    "status": "offline",
                },
            )
        return telemetry


# What every position block carries besides the fix itself: how fresh the fix is and the
# heading with its source and, when there is none, the reason. Never cached or refilled.
POSITION_TRUST_KEYS = (
    "accuracy_source",  # gst | assumed_rtk | unknown: what the accuracy figure is
    "fix_state",
    "age_s",
    "stale",
    "heading",
    "heading_source",
    "heading_uncertainty_deg",
    "heading_age_s",
    "heading_reason",
)


def _heading_block() -> dict[str, Any]:
    """The navigation service's heading, with its source and the reason when there is none."""
    try:
        from .navigation_service import NavigationService

        return NavigationService.get_instance().heading_report()
    except Exception as exc:  # telemetry must not fail because navigation is not up
        return {
            "heading": None,
            "heading_source": "none",
            "heading_uncertainty_deg": None,
            "heading_age_s": None,
            "heading_reason": f"navigation service unavailable ({type(exc).__name__})",
        }


def _battery_freshness(power: Any | None) -> dict[str, Any]:
    """How far to trust the battery block: the same keys with or without a reading.

    ``percent_source`` is always ``voltage_estimate``: there is no coulomb
    counter, the percentage is read off the pack voltage. ``stale`` and
    ``age_s`` are null when there is no reading at all.
    """
    stamp = getattr(power, "timestamp", None)
    return {
        "percent_source": "voltage_estimate",
        "stale": bool(getattr(power, "stale", False)) if power is not None else None,
        "age_s": round(max(0.0, (datetime.now(UTC) - stamp).total_seconds()), 3)
        if isinstance(stamp, datetime)
        else None,
    }


def _motor_status() -> str:
    """Drive status from the tractor's last commanded state (there is no feedback sensor)."""
    try:
        from .tractor_service import get_tractor_service

        return "moving" if get_tractor_service().state.moving else "idle"
    except Exception:
        return "unknown"


# Global WebSocket hub instance
websocket_hub = WebSocketHub()
weather_service.register_sensor_manager(lambda: websocket_hub._sensor_manager)
