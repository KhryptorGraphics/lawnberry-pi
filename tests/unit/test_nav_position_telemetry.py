"""Every position block the API and the WebSocket publish carries its trust fields.

``GET /api/v2/dashboard/telemetry`` rebuilt ``position`` from a fixed key list that left
out ``fix_state``, ``age_s`` and ``stale`` (the hub produced them; the route dropped
them), and the ``telemetry.navigation`` topic refilled a missing fix from its cache.
SIM only.
"""

import pytest

from backend.src.api.routers.telemetry import dashboard_telemetry
from backend.src.models import SensorData
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.services import websocket_hub as hub_module
from backend.src.services.navigation_service import NavigationService
from backend.src.services.websocket_hub import POSITION_TRUST_KEYS, WebSocketHub


@pytest.fixture(autouse=True)
def _no_shared_telemetry_sample_from_another_test(monkeypatch):
    """The dashboard reads the hub's shared sample (``current_telemetry``); a test that swaps
    the telemetry source must not get the previous test's sample from that cache."""
    monkeypatch.setattr(hub_module.websocket_hub, "_telemetry_cache", None)


EVERY_KEY = {
    "latitude",
    "longitude",
    "accuracy",
    "satellites",
    "hdop",
    "rtk_status",
    *POSITION_TRUST_KEYS,
}


def _hardware_telemetry(position: dict) -> dict:
    return {
        "source": "hardware",
        "simulated": False,
        "battery": {"percentage": 80.0, "voltage": 12.4},
        "position": position,
        "imu": {"calibration": 3},
    }


FRESH = {
    "latitude": 40.0,
    "longitude": -75.0,
    "altitude": 10.0,
    "accuracy": 0.02,
    "gps_mode": "lc29h_uart",
    "satellites": 22,
    "hdop": 0.6,
    "rtk_status": "RTK_FIXED",
    "fix_state": "fresh",
    "age_s": 0.12,
    "stale": False,
    "heading": 91.5,
    "heading_source": "imu_fused",
    "heading_uncertainty_deg": 1.4,
    "heading_age_s": 22.0,
    "heading_reason": None,
}


async def test_dashboard_telemetry_passes_the_trust_fields_through(monkeypatch):
    async def fake():
        return _hardware_telemetry(dict(FRESH))

    monkeypatch.setattr(hub_module.websocket_hub, "_generate_telemetry", fake)
    position = (await dashboard_telemetry())["position"]
    assert EVERY_KEY <= set(position)
    assert position["fix_state"] == "fresh" and position["stale"] is False
    assert position["age_s"] == 0.12 and position["satellites"] == 22 and position["hdop"] == 0.6
    assert position["heading"] == 91.5 and position["heading_source"] == "imu_fused"


async def test_a_stale_fix_is_reported_as_stale_not_as_empty(monkeypatch):
    stale = dict(
        FRESH, latitude=None, longitude=None, fix_state="stale", stale=True, age_s=7.3, heading=None
    )
    stale.update(heading_source="none", heading_reason="No heading: drive forward")

    async def fake():
        return _hardware_telemetry(stale)

    monkeypatch.setattr(hub_module.websocket_hub, "_generate_telemetry", fake)
    position = (await dashboard_telemetry())["position"]
    assert position["fix_state"] == "stale" and position["stale"] is True
    assert position["latitude"] is None and position["heading"] is None
    assert position["heading_reason"].startswith("No heading")


async def test_the_sim_and_fallback_branches_carry_the_same_keys(monkeypatch):
    async def fake():  # the block the hub builds without a sensor manager
        return {
            "source": "simulated",
            "simulated": True,
            "position": {
                "latitude": None,
                "longitude": None,
                "accuracy": None,
                "gps_mode": None,
                "hdop": None,
                "satellites": None,
                "rtk_status": None,
                "fix_state": "unavailable",
                "age_s": None,
                "stale": False,
                "heading": None,
                "heading_source": "none",
                "heading_uncertainty_deg": None,
                "heading_age_s": None,
                "heading_reason": "No heading yet",
            },
        }

    monkeypatch.setattr(hub_module.websocket_hub, "_generate_telemetry", fake)
    position = (await dashboard_telemetry())["position"]
    assert EVERY_KEY <= set(position)
    assert position["fix_state"] == "unavailable"


async def test_the_real_sim_telemetry_has_every_key():
    position = (await dashboard_telemetry())["position"]
    assert EVERY_KEY <= set(position)
    assert position["fix_state"] is not None and position["stale"] is not None
    assert "heading_source" in position and "heading_reason" in position


# ----------------------------------------------------------- the WebSocket topic


class _Spy(WebSocketHub):
    def __init__(self):
        super().__init__()
        self.sent: list[tuple[str, dict]] = []

    async def broadcast_to_topic(self, topic, data):
        self.sent.append((topic, data))


async def test_a_lost_fix_is_not_refilled_from_the_cache():
    hub = _Spy()
    await hub._broadcast_telemetry_topics({"source": "hardware", "position": dict(FRESH)})
    lost = dict(FRESH, latitude=None, longitude=None, accuracy=None, fix_state="stale")
    lost.update(stale=True, age_s=9.0, heading=None, heading_source="none", satellites=None)
    await hub._broadcast_telemetry_topics({"source": "hardware", "position": lost})

    live, gone = [d["position"] for t, d in hub.sent if t == "telemetry.navigation"]
    assert live["latitude"] == 40.0 and live["heading_source"] == "imu_fused"
    assert gone["latitude"] is None and gone["longitude"] is None  # never the old position
    assert gone["accuracy"] is None and gone["satellites"] is None
    assert gone["fix_state"] == "stale" and gone["stale"] is True and gone["age_s"] == 9.0
    assert EVERY_KEY <= set(gone)


async def test_a_live_fix_shows_only_its_own_fields_never_an_earlier_readings():
    """A fix is one GGA-anchored epoch (``nmea_feed``): a field it lacks is unknown, not the
    previous reading's (audit GPS-05)."""
    hub = _Spy()
    await hub._broadcast_telemetry_topics({"source": "hardware", "position": dict(FRESH)})
    partial = dict(FRESH, altitude=None, accuracy=None, hdop=None)
    await hub._broadcast_telemetry_topics({"source": "hardware", "position": partial})
    second = [d["position"] for t, d in hub.sent if t == "telemetry.navigation"][1]
    assert second["hdop"] is None and second["altitude"] is None
    assert second["accuracy"] is None
    assert second["fix_state"] == "fresh"  # the trust fields are the latest, never cached


# ---------------------------------------------------------------- the heading block


async def test_the_hub_heading_block_is_the_navigation_services(monkeypatch):
    nav = NavigationService()
    monkeypatch.setattr(NavigationService, "_instance", nav)
    block = hub_module._heading_block()
    assert block["heading"] is None and block["heading_source"] == "none"
    assert "Drive the mower forward" in block["heading_reason"]

    await nav.update_navigation_state(
        SensorData(gps=GpsReading(latitude=40.0, longitude=-75.0), imu=ImuReading(yaw=271.46))
    )
    block = hub_module._heading_block()
    assert block["heading"] == pytest.approx(271.5) and block["heading_source"] == "imu_absolute"
    assert block["heading_reason"] is None and block["heading_age_s"] == 0.0
    assert set(block) == {k for k in POSITION_TRUST_KEYS if k.startswith("heading")}


async def test_a_fix_that_drops_from_rtk_shows_an_unknown_accuracy_not_the_last_one():
    """Review 4: a single-point fix has no accuracy (HDOP is not metres); never 0, never stale."""
    hub = _Spy()
    await hub._broadcast_telemetry_topics(
        {"source": "hardware", "position": dict(FRESH, accuracy_source="assumed_rtk")}
    )
    single = dict(FRESH, accuracy=None, accuracy_source="unknown", rtk_status="GPS_FIX")
    await hub._broadcast_telemetry_topics({"source": "hardware", "position": single})
    rtk, dropped = [d for t, d in hub.sent if t == "telemetry.navigation"]
    assert rtk["position"]["accuracy"] == 0.02
    assert rtk["position"]["accuracy_source"] == "assumed_rtk"
    assert dropped["position"]["accuracy"] is None and "accuracy_m" not in dropped
    assert dropped["position"]["accuracy_source"] == "unknown"
    assert dropped["position"]["rtk_status"] == "GPS_FIX"
    assert dropped["position"]["latitude"] == 40.0  # the fix itself is live


async def test_every_telemetry_position_says_what_its_accuracy_is():
    position = (await dashboard_telemetry())["position"]
    assert position["accuracy_source"] in ("gst", "assumed_rtk", "unknown")
