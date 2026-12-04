"""Topic broadcasts of the WebSocket hub: one telemetry snapshot fanned out per topic.

Split out of ``websocket_hub.py`` (which re-exports ``CONTROLLERS_TOPIC_PERIOD_S``).
``TopicsMixin`` runs on ``WebSocketHub``.
"""

import logging
import time
from typing import Any

from ..core.system_metrics import performance_payload, wireless_signal
from ..services.remote_access_service import (
    STATUS_PATH as REMOTE_ACCESS_STATUS_PATH,
)
from ..services.remote_access_service import (
    RemoteAccessService,
    RemoteAccessStatus,
)
from ..services.weather_service import weather_service
from .websocket_telemetry import POSITION_TRUST_KEYS

logger = logging.getLogger(__name__)

# Period of the telemetry.controllers topic. The failover design keeps dashboard
# updates at about 1 Hz, apart from the 5 Hz peer heartbeat.
CONTROLLERS_TOPIC_PERIOD_S = 1.0


class TopicsMixin:
    """Per-topic broadcasts for ``WebSocketHub``."""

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
