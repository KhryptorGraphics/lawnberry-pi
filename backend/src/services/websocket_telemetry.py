"""Telemetry snapshots for the WebSocket hub: hardware readings, or simulated ones.

Split out of ``websocket_hub.py`` (which re-exports the public names). ``TelemetryMixin``
runs on ``WebSocketHub``; the module helpers say how far a position, heading and battery
reading can be trusted.
"""

import asyncio
import logging
import math
import time
from datetime import UTC, datetime
from typing import Any

from ..core.simulation import is_simulation_mode
from ..core.system_metrics import uptime_seconds

logger = logging.getLogger(__name__)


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


class TelemetryMixin:
    """``_generate_telemetry`` for ``WebSocketHub``."""

    async def _generate_telemetry(self) -> dict:
        """Generate telemetry from hardware when SIM_MODE=0, otherwise simulated.

        Safe on CI: imports and hardware init are lazy and wrapped in try/except.
        """
        sim_mode = is_simulation_mode()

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
                    # Sense HAT (LSM9DS1): the gyroscope offset is all it calibrates.
                    "gyro_offset_estimated": 2,
                    "gyro_offset_unknown": 1,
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
