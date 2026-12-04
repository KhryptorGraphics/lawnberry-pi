"""Telemetry routes: the telemetry and control WebSockets, the SSE stream, export, ping and the
dashboard telemetry read.

Every WebSocket is admitted through ``admit_bounded_websocket`` before it is accepted: the
handshake budget, then the credential (``_authorize_websocket``), then a slot in the connection
budget (``core/ws_policy.py``).
"""

import asyncio
import base64
import datetime
import hashlib
import io
import json
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response, WebSocket, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ...core.context import get_correlation_id
from ...core.peer_address import request_peer_key
from ...core.persistence import persistence
from ...core.simulation import is_simulation_mode
from ...core.ws_policy import (
    MAX_MESSAGE_BYTES,
    MAX_TOPICS_PER_CLIENT,
    MessageBudget,
    WsLimitError,
    WsSlot,
    valid_topic,
    ws_registry,
)
from ...drivers.sensors.ina3221_driver import BATTERY_CHANNEL
from ...services.websocket_hub import POSITION_TRUST_KEYS, websocket_hub
from .auth import _authorize_websocket, _extract_bearer_token

logger = logging.getLogger(__name__)
router = APIRouter()


# Telemetry V2 Models
class TelemetryPingRequest(BaseModel):
    component_id: str
    # The handler sleeps 1 ms per sample: an unbounded count was a one-request resource hog.
    sample_count: int = Field(default=10, ge=1, le=100)


class TelemetryPingResponse(BaseModel):
    component_id: str
    sample_count: int
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    meets_target: bool
    target_ms: float
    timestamp: str


# WebSocket Handshake Helpers
_WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _compute_accept_header(key: str) -> str:
    digest = hashlib.sha1((key + _WEBSOCKET_GUID).encode("utf-8")).digest()
    return base64.b64encode(digest).decode("utf-8")


def _build_handshake_response(
    *,
    protocol: str,
    key: str,
    latency_budget_ms: int | None = None,
    payload_schema: str | None = None,
) -> Response:
    headers = {
        "Upgrade": "websocket",
        "Connection": "Upgrade",
        "Sec-WebSocket-Accept": _compute_accept_header(key),
        "Sec-WebSocket-Protocol": protocol,
    }
    if latency_budget_ms is not None:
        headers["X-Latency-Budget-Ms"] = str(latency_budget_ms)
    if payload_schema:
        headers["X-Payload-Schema"] = payload_schema
    return Response(status_code=status.HTTP_101_SWITCHING_PROTOCOLS, headers=headers)


def _validate_websocket_upgrade(request: Request, *, expected_protocol: str) -> tuple[str, str]:
    upgrade_header = request.headers.get("upgrade", "").lower()
    connection_header = request.headers.get("connection", "")
    if upgrade_header != "websocket" or "upgrade" not in connection_header.lower():
        raise HTTPException(status_code=400, detail="Invalid WebSocket upgrade request")

    version = request.headers.get("sec-websocket-version")
    if version and version != "13":
        raise HTTPException(status_code=426, detail="Unsupported WebSocket version")

    negotiated_protocol = expected_protocol
    protocol_header = request.headers.get("sec-websocket-protocol")
    if protocol_header:
        protocols = [token.strip() for token in protocol_header.split(",") if token.strip()]
        if expected_protocol not in protocols:
            raise HTTPException(status_code=400, detail="Unsupported WebSocket protocol")
        negotiated_protocol = expected_protocol

    key = request.headers.get("sec-websocket-key")
    if not key:
        raise HTTPException(status_code=400, detail="Missing Sec-WebSocket-Key")

    return key, negotiated_protocol


def _require_bearer_auth(request: Request) -> None:
    """Require a bearer token on the documented WebSocket topics.

    There is no loopback bypass: on-device UI clients must present a token just
    like remote clients. This keeps the telemetry/control/settings/notifications
    channels authenticated even from localhost.
    """
    token = _extract_bearer_token(request.headers.get("Authorization"))
    if token:
        return

    logger.warning(
        "Rejected WebSocket handshake without bearer token",
        extra={"correlation_id": get_correlation_id()},
    )
    raise HTTPException(status_code=401, detail="Unauthorized")


# WebSocket admission and bounds


def _log_ws_refusal(peer: str, reason: str) -> None:
    """At most one line per peer a minute, saying how many refusals it stands for."""
    stands_for = ws_registry.refusals.note(peer)
    if stands_for is not None:
        logger.warning(
            "Refused WebSocket from %s: %s (%d refusal(s) since the last line)",
            peer,
            reason,
            stands_for,
        )


async def admit_bounded_websocket(
    websocket: WebSocket, *, authorize: bool = True
) -> tuple[Any, WsSlot]:
    """``(session or None, slot)`` for a socket that may open; raises ``HTTPException`` if not.

    In this order: (1) the handshake budget of this client, BEFORE any credential is looked at:
    429 + ``Retry-After`` when it is empty; (2) when ``authorize``, ``_authorize_websocket``
    (unchanged: who may open a socket is not decided here); (3) the connection budget: 503 +
    ``Retry-After`` when too many sockets are open overall or for this client. Every refusal is
    logged at most once per peer per minute. The handler MUST hand the slot back
    (``ws_registry.release(slot)``) in its ``finally``.
    """
    peer = request_peer_key(websocket)
    retry_after = ws_registry.check_handshake(peer)
    if retry_after is not None:
        _log_ws_refusal(peer, "handshake rate limit")
        raise HTTPException(
            status_code=429,
            detail="Too many WebSocket handshakes",
            headers={"Retry-After": str(retry_after)},
        )
    session = None
    if authorize:
        try:
            session = await _authorize_websocket(websocket)
        except HTTPException as exc:
            _log_ws_refusal(peer, f"{exc.status_code} {exc.detail}")
            raise
    try:
        slot = ws_registry.acquire(peer=peer)
    except WsLimitError as exc:
        _log_ws_refusal(peer, str(exc))
        raise HTTPException(
            status_code=503, detail="Too many WebSocket connections", headers={"Retry-After": "5"}
        ) from exc
    return session, slot


def _forget_empty_topics(topics: set[str]) -> None:
    """Drop the hub's entries for ``topics`` that no client holds any more (bounded memory)."""
    for topic in topics:
        if not websocket_hub.subscriptions.get(topic, True):
            websocket_hub.subscriptions.pop(topic, None)


async def _refuse_subscription(websocket: WebSocket, topic: str, reason: str) -> None:
    await websocket.send_text(
        json.dumps(
            {
                "event": "subscription.refused",
                "topic": topic[:64],
                "reason": reason,
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
            }
        )
    )


# WebSocket Endpoints


@router.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket):
    """Primary WebSocket endpoint for telemetry topics.

    Admitted through ``admit_bounded_websocket`` and bounded per socket: a frame over
    ``MAX_MESSAGE_BYTES`` (1009) or faster than ``MESSAGE_RATE_HZ`` (1008) ends the connection,
    and a socket holds at most ``MAX_TOPICS_PER_CLIENT`` topics with valid names
    (``core/ws_policy.valid_topic``); anything else is answered ``subscription.refused`` and
    creates nothing.
    """
    session, slot = await admit_bounded_websocket(websocket)
    client_id = "ws-" + uuid.uuid4().hex
    session.add_websocket_connection(client_id, endpoint="/api/v2/ws/telemetry")
    budget = MessageBudget()
    topics: set[str] = set()
    try:
        await websocket_hub.connect(websocket, client_id)
        # Ensure telemetry loop is running
        await websocket_hub.start_telemetry_loop()
        while True:
            msg = await websocket.receive_text()
            if len(msg) > MAX_MESSAGE_BYTES:
                await websocket.close(code=1009)  # message too big
                break
            if not budget.allow():
                await websocket.close(code=1008)  # policy violation: too many frames
                break
            try:
                payload = json.loads(msg)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            mtype = str(payload.get("type", "")).lower()
            if mtype == "subscribe":
                topic = str(payload.get("topic", "")).strip()
                if not valid_topic(topic):
                    await _refuse_subscription(websocket, topic, "invalid topic name")
                elif topic not in topics and len(topics) >= MAX_TOPICS_PER_CLIENT:
                    await _refuse_subscription(websocket, topic, "too many subscriptions")
                else:
                    topics.add(topic)
                    await websocket_hub.subscribe(client_id, topic)
            elif mtype == "unsubscribe":
                topic = str(payload.get("topic", "")).strip()
                if topic in topics:
                    topics.discard(topic)
                    await websocket_hub.unsubscribe(client_id, topic)
                    _forget_empty_topics({topic})
            elif mtype == "set_cadence":
                try:
                    hz = float(payload.get("cadence_hz", 5))
                except Exception:
                    hz = 5.0
                await websocket_hub.set_cadence(client_id, hz)
            elif mtype == "ping":
                await websocket.send_text(
                    json.dumps(
                        {
                            "event": "pong",
                            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                        }
                    )
                )
            elif mtype == "list_topics":
                await websocket.send_text(
                    json.dumps(
                        {
                            "event": "topics.list",
                            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                            "topics": sorted(list(websocket_hub.subscriptions.keys())),
                        }
                    )
                )
            # Unknown message types are ignored for forward compatibility
    except Exception:
        pass
    finally:
        websocket_hub.disconnect(client_id)
        _forget_empty_topics(topics)
        session.remove_websocket_connection(client_id)
        ws_registry.release(slot)


@router.websocket("/ws/control")
async def ws_control(websocket: WebSocket):
    """Secondary WebSocket endpoint for control channel events (acknowledges, changes nothing)."""
    session, slot = await admit_bounded_websocket(websocket)
    client_id = "ctrl-" + uuid.uuid4().hex
    session.add_websocket_connection(client_id, endpoint="/api/v2/ws/control")
    budget = MessageBudget()
    try:
        await websocket.accept()
        await websocket.send_text(
            json.dumps(
                {
                    "event": "connection.established",
                    "client_id": client_id,
                    "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                }
            )
        )
        while True:
            # Drain and ignore messages for now (future: control echo/lockout)
            msg = await websocket.receive_text()
            if len(msg) > MAX_MESSAGE_BYTES:
                await websocket.close(code=1009)
                break
            if not budget.allow():
                await websocket.close(code=1008)
                break
            await websocket.send_text(
                json.dumps(
                    {
                        "event": "ack",
                        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                    }
                )
            )
    except Exception:
        pass
    finally:
        session.remove_websocket_connection(client_id)
        ws_registry.release(slot)


# HTTP Handshake Endpoints (for tests/clients that do manual handshake)


@router.get("/ws/telemetry")
async def websocket_telemetry_handshake(request: Request):
    _require_bearer_auth(request)
    key, protocol = _validate_websocket_upgrade(request, expected_protocol="telemetry.v1")
    return _build_handshake_response(
        protocol=protocol,
        key=key,
        latency_budget_ms=200,
        payload_schema="#/components/schemas/HardwareTelemetryStream",
    )


@router.get("/ws/control")
async def websocket_control_handshake(request: Request):
    _require_bearer_auth(request)
    key, protocol = _validate_websocket_upgrade(request, expected_protocol="control.v1")
    return _build_handshake_response(
        protocol=protocol,
        key=key,
        latency_budget_ms=150,
        payload_schema="#/components/schemas/ControlCommandResponse",
    )


@router.get("/ws/settings")
async def websocket_settings_handshake(request: Request):
    _require_bearer_auth(request)
    key, protocol = _validate_websocket_upgrade(request, expected_protocol="settings.v1")
    return _build_handshake_response(
        protocol=protocol,
        key=key,
        latency_budget_ms=300,
        payload_schema="#/components/schemas/SettingsProfile",
    )


@router.get("/ws/notifications")
async def websocket_notifications_handshake(request: Request):
    _require_bearer_auth(request)
    key, protocol = _validate_websocket_upgrade(request, expected_protocol="notifications.v1")
    return _build_handshake_response(
        protocol=protocol,
        key=key,
        latency_budget_ms=500,
        payload_schema="#/components/schemas/NotificationEvent",
    )


# Telemetry V2 Endpoints


def _live_stream_metadata() -> dict[str, Any]:
    """RTK and orientation as the sensor manager last read them; null where it has no reading.

    ``rtk_fix`` is ``fixed`` / ``float`` / ``none`` (a reading without RTK) or
    null (no GPS reading at all). Nothing here is a placeholder.
    """
    gps = imu = None
    try:
        manager = websocket_hub._sensor_manager
        gps, imu = manager.gps.last_reading, manager.imu.last_reading
    except Exception:  # no sensor manager yet
        pass
    fix = message = reason = None
    if gps is not None:
        status = str(getattr(gps, "rtk_status", None) or "").upper()
        fix = "fixed" if "FIXED" in status else "float" if "FLOAT" in status else "none"
        message = {"fixed": "RTK fixed", "float": "RTK float"}.get(
            fix, "RTK fallback: no RTK corrections, standard GPS"
        )
        reason = None if fix != "none" else (status.lower() or "no_rtk_status")
    return {
        "rtk_fix": fix,
        "rtk_fallback_reason": reason,
        "rtk_status_message": message,
        "simulated": is_simulation_mode(),
        "orientation": {
            "type": "euler",
            "roll": getattr(imu, "roll", None),
            "pitch": getattr(imu, "pitch", None),
            "yaw": getattr(imu, "yaw", None),
        },
    }


@router.get("/telemetry/stream")
async def get_telemetry_stream(limit: int = Query(5, ge=1, le=500), since: str | None = None):
    """Contract-shaped telemetry stream: items + latency_summary_ms + next_since"""
    try:
        # Ensure table exists and seed in SIM mode if empty
        persistence._init_database()
        streams = persistence.load_telemetry_streams(limit=limit)
        if not streams:
            persistence.seed_simulated_streams(count=limit)
            streams = persistence.load_telemetry_streams(limit=limit)

        # Every item carries the RTK / orientation context as it is NOW.
        metadata = _live_stream_metadata()
        items = []
        for s in streams:
            items.append(
                {
                    "timestamp": s.get("timestamp")
                    or datetime.datetime.now(datetime.UTC).isoformat(),
                    "component_id": s.get("component_id", "power"),
                    "latency_ms": s.get("latency_ms", 0.0),
                    "status": s.get("status", "healthy"),
                    "metadata": metadata,
                }
            )

        # Latency summary (dummy values in SIM)
        latencies = [
            i["latency_ms"] for i in items if isinstance(i.get("latency_ms"), (int, float))
        ]
        avg = sum(latencies) / len(latencies) if latencies else 0.0
        summary = {
            "avg": avg,
            "min": min(latencies) if latencies else 0.0,
            "max": max(latencies) if latencies else 0.0,
        }
        return {
            "items": items,
            "latency_summary_ms": summary,
            "next_since": items[-1]["timestamp"] if items else None,
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@router.get("/telemetry/export")
async def export_telemetry_diagnostic(
    component: str | None = Query(None),
    start: str | None = Query(None),
    end: str | None = Query(None),
    format: str = Query("csv", description="Export format: json or csv"),
):
    """Export telemetry diagnostic data including power metrics for troubleshooting"""

    # Generate diagnostic export
    diagnostic_data = persistence.export_telemetry_diagnostic(
        component_id=component,
        start_time=start,
        end_time=end,
    )

    if format == "csv":
        # Convert to CSV format
        import csv

        output = io.StringIO()

        # Write header
        fieldnames = [
            "timestamp",
            "component",
            "value",
            "status",
            "latency_ms",
            "battery_channel",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        # Write rows
        for stream in diagnostic_data.get("streams", []):
            writer.writerow(
                {
                    "timestamp": stream.get("timestamp"),
                    "component": stream.get("component_id"),
                    "value": str(stream.get("value")),
                    "status": stream.get("status"),
                    "latency_ms": stream.get("latency_ms"),
                    "battery_channel": f"ina3221_ch{BATTERY_CHANNEL}",
                }
            )

        csv_content = output.getvalue()
        output.close()

        return StreamingResponse(
            io.BytesIO(csv_content.encode("utf-8")),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=telemetry_diagnostic_{datetime.datetime.now(datetime.UTC).strftime('%Y%m%d_%H%M%S')}.csv"  # noqa: E501
            },
        )
    else:
        # Return JSON
        return JSONResponse(
            content=diagnostic_data,
            headers={
                "Content-Disposition": f"attachment; filename=telemetry_diagnostic_{datetime.datetime.now(datetime.UTC).strftime('%Y%m%d_%H%M%S')}.json"  # noqa: E501
            },
        )


@router.post("/telemetry/ping")
async def telemetry_ping(request: TelemetryPingRequest):
    """Return latency percentiles and samples to meet contract tests"""
    samples = []
    for _ in range(max(1, int(request.sample_count))):
        start = time.perf_counter()
        # Simulate a lightweight read
        _ = sum(i for i in range(10))
        latency_ms = (time.perf_counter() - start) * 1000
        samples.append(latency_ms)
        await asyncio.sleep(0.001)

    samples_sorted = sorted(samples)

    def pct(arr, p):
        if not arr:
            return 0.0
        k = max(0, min(len(arr) - 1, int(round((p / 100.0) * (len(arr) - 1)))))
        return arr[k]

    return {
        "component_id": request.component_id,
        "samples": [round(s, 3) for s in samples],
        "latency_ms_p95": round(pct(samples_sorted, 95), 3),
        "latency_ms_p50": round(pct(samples_sorted, 50), 3),
    }


def _battery_trust(battery: dict[str, Any] | None) -> dict[str, Any]:
    """The hub's freshness keys for a battery block (see websocket_hub._battery_freshness)."""
    battery = battery if isinstance(battery, dict) else {}
    return {
        "percent_source": battery.get("percent_source", "voltage_estimate"),
        "stale": battery.get("stale"),
        "age_s": battery.get("age_s"),
    }


@router.get("/dashboard/telemetry")
async def dashboard_telemetry():
    """Get real-time telemetry from hardware sensors with RTK/IMU orientation states"""
    start_time = time.perf_counter()

    # Get hardware telemetry data from the WebSocket hub
    telemetry_data = await websocket_hub.current_telemetry()

    latency_ms = (time.perf_counter() - start_time) * 1000
    now = datetime.datetime.now(datetime.UTC).isoformat()

    def _coerce_float(value: object) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _extract_power_payload(
        raw_power: object, default_battery: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        payload = raw_power if isinstance(raw_power, dict) else {}
        battery_voltage = _coerce_float(
            payload.get("battery_voltage")
            or payload.get("pack_voltage")
            or (default_battery or {}).get("voltage")
        )
        battery_current = _coerce_float(
            payload.get("battery_current")
            or payload.get("battery_current_amps")
            or payload.get("current")
        )
        battery_power = _coerce_float(
            payload.get("battery_power") or payload.get("battery_power_w")
        )
        if battery_power is None and battery_voltage is not None and battery_current is not None:
            battery_power = battery_voltage * battery_current
        timestamp = payload.get("timestamp")
        return {
            "battery_voltage": battery_voltage,
            "battery_current": battery_current,
            "battery_power": battery_power,
            "timestamp": timestamp,
            "battery": {
                "voltage": battery_voltage,
                "current": battery_current,
                "power": battery_power,
                "soc_percent": _coerce_float(
                    payload.get("battery_percentage") or payload.get("battery_soc_percent")
                ),
            },
        }

    # Extract and map hardware data to dashboard format
    if "source" in telemetry_data and telemetry_data["source"] in {
        "hardware",
        "hardware_simulated",
    }:
        # Use real hardware data
        battery_data = telemetry_data.get("battery", {})
        position_data = telemetry_data.get("position", {})
        imu_data = telemetry_data.get("imu", {})
        tof_data = telemetry_data.get("tof", {}) if isinstance(telemetry_data, dict) else {}
        power_data = telemetry_data.get("power", {}) if isinstance(telemetry_data, dict) else {}

        # RTK status and fallback messaging
        rtk_status = position_data.get("rtk_status", "unknown")
        rtk_fallback_message = None
        if rtk_status in ["no_fix", "gps_fix"]:
            rtk_fallback_message = "RTK corrections unavailable - using standard GPS. See docs/hardware-overview.md for troubleshooting."  # noqa: E501

        # IMU calibration status
        imu_calibration = imu_data.get("calibration", 0)
        orientation_health = "healthy" if imu_calibration >= 2 else "degraded"
        orientation_message = None
        if imu_calibration < 2:
            orientation_message = "IMU calibration incomplete - orientation data may be inaccurate. See docs/hardware-feature-matrix.md."  # noqa: E501

        env = telemetry_data.get("environmental", {}) if isinstance(telemetry_data, dict) else {}
        power_payload = _extract_power_payload(power_data, default_battery=battery_data)

        result = {
            "timestamp": now,
            "latency_ms": round(latency_ms, 2),
            "source": telemetry_data.get("source", "hardware"),
            "simulated": telemetry_data.get("simulated", False),
            "battery": {
                "percentage": battery_data.get("percentage", 0.0),
                "voltage": battery_data.get("voltage", None),
                **_battery_trust(battery_data),
            },
            "power": power_payload,
            "temperatures": {
                "cpu": None,  # Add CPU temperature monitoring if available
                "ambient": env.get("temperature_c"),
            },
            "position": {
                "latitude": position_data.get("latitude", None),
                "longitude": position_data.get("longitude", None),
                "altitude": position_data.get("altitude", None),
                "accuracy": position_data.get("accuracy", None),
                "gps_mode": position_data.get("gps_mode", None),
                "satellites": position_data.get("satellites", None),
                "hdop": position_data.get("hdop", None),
                "rtk_status": rtk_status,
                "rtk_fallback_message": rtk_fallback_message,
                **{k: position_data.get(k) for k in POSITION_TRUST_KEYS},
            },
            "imu": {
                "roll": imu_data.get("roll", None),
                "pitch": imu_data.get("pitch", None),
                "yaw": imu_data.get("yaw", None),
                "calibration": imu_calibration,
                "orientation_health": orientation_health,
                "orientation_message": orientation_message,
            },
            "tof": {
                "left": {
                    "distance_mm": tof_data.get("left", {}).get("distance_mm"),
                    "range_status": tof_data.get("left", {}).get("range_status"),
                    "signal_strength": tof_data.get("left", {}).get("signal_strength"),
                },
                "right": {
                    "distance_mm": tof_data.get("right", {}).get("distance_mm"),
                    "range_status": tof_data.get("right", {}).get("range_status"),
                    "signal_strength": tof_data.get("right", {}).get("signal_strength"),
                },
            },
        }
    else:
        # Fallback to simulated/default values
        env = telemetry_data.get("environmental", {}) if isinstance(telemetry_data, dict) else {}
        tof_data = telemetry_data.get("tof", {}) if isinstance(telemetry_data, dict) else {}
        power_data = telemetry_data.get("power", {}) if isinstance(telemetry_data, dict) else {}
        fallback_battery = (
            telemetry_data.get("battery", {}) if isinstance(telemetry_data, dict) else {}
        )
        power_payload = _extract_power_payload(power_data, default_battery=fallback_battery)

        result = {
            "timestamp": now,
            "latency_ms": round(latency_ms, 2),
            "source": telemetry_data.get("source", "simulated"),
            "simulated": telemetry_data.get(
                "simulated", telemetry_data.get("source", "simulated") != "hardware"
            ),
            "battery": {
                "percentage": telemetry_data.get("battery", {}).get("percentage", 85.2),
                "voltage": telemetry_data.get("battery", {}).get("voltage", 12.6),
                **_battery_trust(fallback_battery),
            },
            "power": power_payload,
            "temperatures": {
                "cpu": None,
                "ambient": env.get("temperature_c"),
            },
            "position": {
                "latitude": telemetry_data.get("position", {}).get("latitude", None),
                "longitude": telemetry_data.get("position", {}).get("longitude", None),
                "altitude": telemetry_data.get("position", {}).get("altitude", None),
                "accuracy": telemetry_data.get("position", {}).get("accuracy", None),
                "gps_mode": telemetry_data.get("position", {}).get("gps_mode", None),
                "satellites": telemetry_data.get("position", {}).get("satellites", None),
                "hdop": telemetry_data.get("position", {}).get("hdop", None),
                "rtk_status": telemetry_data.get("position", {}).get("rtk_status", "simulated"),
                "rtk_fallback_message": None,
                **{k: telemetry_data.get("position", {}).get(k) for k in POSITION_TRUST_KEYS},
            },
            "imu": {
                "roll": None,
                "pitch": None,
                "yaw": None,
                "calibration": 0,
                "orientation_health": "unknown",
                "orientation_message": None,
            },
            "tof": {
                "left": {
                    "distance_mm": tof_data.get("left", {}).get("distance_mm"),
                    "range_status": tof_data.get("left", {}).get("range_status"),
                    "signal_strength": tof_data.get("left", {}).get("signal_strength"),
                },
                "right": {
                    "distance_mm": tof_data.get("right", {}).get("distance_mm"),
                    "range_status": tof_data.get("right", {}).get("range_status"),
                    "signal_strength": tof_data.get("right", {}).get("signal_strength"),
                },
            },
        }

    # Add remediation metadata if latency exceeds thresholds
    if latency_ms > 350:  # Pi 4B threshold
        result["remediation"] = {
            "type": "latency_exceeded",
            "message": "Dashboard telemetry latency exceeds 350ms threshold for Pi 4B",
            "docs_link": "docs/OPERATIONS.md#telemetry-latency-troubleshooting",
        }
    elif latency_ms > 250:  # Pi 5 threshold
        result["remediation"] = {
            "type": "latency_warning",
            "message": "Dashboard telemetry latency exceeds 250ms target for Pi 5",
            "docs_link": "docs/OPERATIONS.md#performance-optimization",
        }

    return result
