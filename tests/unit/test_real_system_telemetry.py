"""No made-up numbers: host metrics are read or reported as null, and the
status booleans follow the real latch and interlocks. SIM only."""

from types import SimpleNamespace

import httpx
import pytest

from backend.src.core import system_metrics
from backend.src.main import app
from backend.src.models.tractor_control import TiltStatus
from backend.src.safety import obstacle_stop
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService
from backend.src.services.websocket_hub import websocket_hub


def test_metrics_parse_real_kernel_formats(tmp_path):
    stat = tmp_path / "stat"
    stat.write_text("cpu  100 0 100 700 100 0 0 0 0 0\n")
    system_metrics._last_cpu = None
    assert system_metrics.cpu_usage_percent(str(stat)) is None  # first sample: no delta yet
    stat.write_text("cpu  150 0 150 800 100 0 0 0 0 0\n")  # +200 total, +100 idle
    assert system_metrics.cpu_usage_percent(str(stat)) == 50.0

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       1000 kB\nMemFree: 100 kB\nMemAvailable:    250 kB\n")
    assert system_metrics.memory_usage_percent(str(meminfo)) == 75.0

    temp = tmp_path / "temp"
    temp.write_text("48312\n")
    assert system_metrics.cpu_temperature_c(str(temp)) == 48.3

    wireless = tmp_path / "wireless"
    wireless.write_text(
        "Inter-| sta-|   Quality        |   Discarded packets\n"
        " face | tus | link level noise |  nwid  crypt   frag  retry   misc\n"
        " wlan0: 0000   54.  -56.  -256        0      0      0      0      0\n"
    )
    assert system_metrics.wireless_signal(str(wireless)) == ("wlan0", -56)


def test_unreadable_sources_give_null_not_a_number(tmp_path):
    missing = str(tmp_path / "nope")
    assert system_metrics.cpu_usage_percent(missing) is None
    assert system_metrics.memory_usage_percent(missing) is None
    assert system_metrics.cpu_temperature_c(missing) is None
    assert system_metrics.disk_usage_percent(missing) is None
    assert system_metrics.wireless_signal(missing) == (None, None)


async def _topics(monkeypatch) -> dict[str, dict]:
    sent: dict[str, dict] = {}

    async def capture(topic, data):
        sent[topic] = data

    monkeypatch.setattr(websocket_hub, "broadcast_to_topic", capture)
    await websocket_hub._broadcast_additional_topics({})
    return sent


async def test_performance_and_connectivity_topics_are_stable_and_flagged(monkeypatch):
    first, second = await _topics(monkeypatch), await _topics(monkeypatch)
    perf = second["system.performance"]
    assert perf["simulated"] is False and perf["source"] == "host"
    # memory and disk do not move between two back-to-back reads; random values did
    for key in ("memory_usage_percent", "disk_usage_percent"):
        assert perf[key] is None or abs(perf[key] - first["system.performance"][key]) < 5.0

    conn = second["system.connectivity"]
    assert conn["simulated"] is False
    assert conn["internet_connected"] is None and conn["mqtt_connected"] is None
    assert conn["wifi_signal_strength"] == first["system.connectivity"]["wifi_signal_strength"]
    assert "telemetry.ultrasonic" not in second


async def test_telemetry_has_no_ultrasonic_block_and_a_real_uptime():
    data = await websocket_hub._generate_telemetry()
    assert "ultrasonic" not in data
    assert data["simulated"] is True  # SIM_MODE feed is flagged
    assert 0 <= data["uptime_seconds"] < 86400  # process uptime, not an epoch


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _sensors(monkeypatch, *, enabled: bool, reading: bool) -> None:
    """A tractor platform, and whether its tilt and obstacle sensors read."""
    tractor = TractorControlService(config={"enabled": enabled})
    tractor.tilt_provider = lambda: TiltStatus(tilt_protection_active=reading)
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    guard = SimpleNamespace(assess=lambda: SimpleNamespace(faults=() if reading else ("tof_left",)))
    monkeypatch.setattr(obstacle_stop, "get_obstacle_guard", lambda: guard)


async def _safety_on_every_route(client) -> list[dict]:
    v2 = (await client.get("/api/v2/status")).json()["safety_status"]
    v1 = (await client.get("/api/v1/status")).json()["safety_status"]
    dashboard = (await client.get("/api/v2/dashboard/status")).json()["safety_status"]
    metrics = (await client.get("/api/v2/dashboard/metrics")).json()["safety"]
    assert metrics.pop("interlocks_active") == len(v2["safety_interlocks"])
    metrics.pop("emergency_stops")
    return [v2, v1, dashboard, metrics]


@pytest.mark.parametrize(
    ("enabled", "reading", "expected"),
    [
        # parked, everything reading
        (True, True, {"tilt_detected": False, "obstacle_detected": False, "blade_safety_ok": True}),
        # the sensors read, but nothing gates a blade on a disabled platform
        (
            False,
            True,
            {"tilt_detected": False, "obstacle_detected": False, "blade_safety_ok": None},
        ),
        # no tilt or obstacle reading: unknown, never "clear"
        (True, False, {"tilt_detected": None, "obstacle_detected": None, "blade_safety_ok": None}),
    ],
    ids=["reading", "platform-disabled", "not-reading"],
)
async def test_what_nothing_measures_is_null_on_every_status_route(
    client, monkeypatch, enabled, reading, expected
):
    _sensors(monkeypatch, enabled=enabled, reading=reading)
    for safety in await _safety_on_every_route(client):
        assert safety == {"emergency_stop_active": False, "safety_interlocks": [], **expected}

    get_safety_trigger_manager().trigger_tilt(40.0, 0.0, 30.0)  # latches the E-stop
    for safety in await _safety_on_every_route(client):
        assert safety["emergency_stop_active"] is True
        assert safety["blade_safety_ok"] is False and safety["tilt_detected"] is True
        assert safety["safety_interlocks"] == ["tilt_detected"]


async def test_status_safety_booleans_follow_the_interlocks(client, monkeypatch):
    _sensors(monkeypatch, enabled=True, reading=True)
    safety = (await client.get("/api/v2/status")).json()["safety_status"]
    assert safety == {
        "emergency_stop_active": False,
        "tilt_detected": False,
        "obstacle_detected": False,
        "blade_safety_ok": True,
        "safety_interlocks": [],
    }

    mgr = get_safety_trigger_manager()
    mgr.trigger_tilt(40.0, 0.0, 30.0)
    safety = (await client.get("/api/v2/status")).json()["safety_status"]
    assert safety["tilt_detected"] is True and safety["obstacle_detected"] is False
    assert safety["emergency_stop_active"] is True and safety["blade_safety_ok"] is False

    mgr.clear_tilt()
    mgr.trigger_obstacle(0.1, 0.3)
    safety = (await client.get("/api/v2/status")).json()["safety_status"]
    assert safety["tilt_detected"] is False and safety["obstacle_detected"] is True


async def test_imu_calibration_is_simulated_in_sim_and_unavailable_on_hardware(client, monkeypatch):
    sim = await client.post("/api/v2/maintenance/imu/calibrate")
    assert sim.status_code == 200 and sim.json()["status"] == "simulated"

    monkeypatch.setenv("SIM_MODE", "0")
    from backend.src.services.calibration_service import (
        CalibrationNotAvailableError,
        imu_calibration_service,
    )

    with pytest.raises(CalibrationNotAvailableError, match="not available on this platform"):
        await imu_calibration_service.run(sensor_manager=object())
