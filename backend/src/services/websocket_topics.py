"""Topic broadcasts of the WebSocket hub: one telemetry snapshot fanned out per topic.

Split out of ``websocket_hub.py`` (which re-exports ``CONTROLLERS_TOPIC_PERIOD_S``).
``TopicsMixin`` runs on ``WebSocketHub``.
"""

import logging
import time
from typing import Any

from ..core.off_loop import Lane, Latest, store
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

# Period of the telemetry.controllers topic: 5 Hz (R1). The peer heartbeat itself runs at
# 5 Hz, and a dashboard that shows a stale controller state for a second is a dashboard that
# shows a dead peer as alive.
CONTROLLERS_TOPIC_PERIOD_S = 0.2
# Period of the telemetry.detections topic (the Alta NPU's advisory detections): 5 Hz, the rate
# the Alta infers at, so the dashboard draws every set it receives.
DETECTIONS_TOPIC_PERIOD_S = 0.2


def _read_remote_access() -> RemoteAccessStatus:
    """The remote-access daemon's settings and status, from its two files."""
    from ..services.remote_access_service import CONFIG_PATH

    try:
        settings = RemoteAccessService.load_config_from_disk(CONFIG_PATH)
    except Exception:
        from ..models.remote_access_config import RemoteAccessConfig

        settings = RemoteAccessConfig()
    try:
        return RemoteAccessService.load_status_from_disk(
            REMOTE_ACCESS_STATUS_PATH,
            configured_provider=settings.provider,
            enabled=settings.enabled,
        )
    except Exception:  # pragma: no cover - defensive
        return RemoteAccessStatus(
            provider=settings.provider,
            configured_provider=settings.provider,
            enabled=settings.enabled,
            active=False,
            message="unavailable",
        )


_remote_access = Latest(
    store,
    _read_remote_access,
    RemoteAccessStatus(
        provider="unknown",
        configured_provider="unknown",
        enabled=False,
        active=False,
        message="not read yet",
    ),
)


def _read_host() -> tuple[dict[str, object], tuple[str | None, int | None]]:
    return performance_payload(), wireless_signal()


# A lane of its own: the kernel answers a read of /proc/net/wireless only when the Wi-Fi driver is
# free, and one that scans is busy for seconds (12 s seen on the development machine).
_host = Latest(
    Lane("host"),
    _read_host,
    (
        {
            "cpu_usage_percent": None,
            "memory_usage_percent": None,
            "disk_usage_percent": None,
            "temperature_c": None,
            "source": "host",
            "simulated": False,
        },
        (None, None),
    ),
)


class TopicsMixin:
    """Per-topic broadcasts for ``WebSocketHub``."""

    # Monotonic time of the next telemetry.detections send; set on the instance by the first.
    _detections_due: float = 0.0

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
            pos = telemetry_data.get("position") or {}
            # One GNSS reading is one unit: its position, fix status, accuracy and HDOP describe
            # the same fix, so nothing is carried over from an earlier reading (audit GPS-05). A
            # live fix with no altitude, speed or HDOP of its own shows none, never the last
            # reading's, and a stale or missing fix shows no old coordinates.
            merged = {
                key: (pos.get(key) if isinstance(pos, dict) else None)
                for key in (
                    "latitude",
                    "longitude",
                    "altitude",
                    "accuracy",
                    "gps_mode",
                    "hdop",
                    "speed",
                    "rtk_status",
                    "satellites",
                    *POSITION_TRUST_KEYS,
                )
            }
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
        from ..services.navigation_service import NavigationService

        try:
            job_data = await build_jobs_progress_payload(
                current_mission_service(),
                NavigationService.get_instance().obstacle_hold_report(),
            )
        except Exception:
            # Telemetry must never break on job-progress derivation.
            job_data = {
                "current_job": "",
                "progress_percent": 0.0,
                "remaining_time_min": 0,
                "status": "idle",
                "source": "idle",
                "obstacle_hold": None,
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

        # Controller status (peer heartbeat, failover state). Sent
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

        # Advisory detections of the Alta's NPU (display only: nothing that moves the mower reads
        # them); the payload is the alta_npu entry of GET /api/v2/ai/detectors.
        if now >= self._detections_due:
            late = now - self._detections_due > DETECTIONS_TOPIC_PERIOD_S
            self._detections_due = (
                now if late else self._detections_due
            ) + DETECTIONS_TOPIC_PERIOD_S
            from ..services.peer_detector_service import get_peer_detector_service

            try:
                detections = get_peer_detector_service().status()
                # The Thor's stereo layer rides the same 5 Hz topic: one message carries every
                # detector, so a dashboard cannot show one of them fresh and the other frozen.
                from ..services.thor_stereo_service import get_thor_stereo_service

                detections["thor_stereo"] = get_thor_stereo_service().status()
                # The Alta's cut-line grid rides it too (advisory; GET /api/v2/ai/cutline).
                from ..services.cutline_service import get_cutline_service

                detections["alta_cutline"] = get_cutline_service().status()
                await self.broadcast_to_topic("telemetry.detections", detections)
            except Exception:
                # Telemetry must never break on the detection report.
                logger.debug("telemetry.detections skipped", exc_info=True)

        # System performance: real host readings, null where one cannot be read.
        # The telemetry loop reads the sensors between two broadcasts: it waits neither for these
        # nor for a disk.
        performance, (wifi_iface, wifi_dbm) = await _host.get()
        await self.broadcast_to_topic("system.performance", performance)

        ra_status = await _remote_access.get()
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
