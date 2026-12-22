"""Settings groups: 422 shape, owner map decision, GPS-policy routes, /settings/schema."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import settings as settings_router

ROOT = "/api/v2/settings"
APPLIES = {"immediately", "on_restart", "stored_only"}
GROUP_URL = {
    "system": "system",
    "security": "security",
    "remote_access": "remote-access",
    "maps": "maps",
}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    return tmp_path


@pytest.fixture
def client(data_dir):
    app = FastAPI()
    app.include_router(settings_router.router, prefix="/api/v2")
    return TestClient(app)


def _unprocessable(resp, field=None):
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert isinstance(body["detail"], str) and body["detail"]
    assert body["errors"] and all({"field", "message"} <= set(e) for e in body["errors"])
    assert body["detail"] == body["errors"][0]["message"]
    if field is not None:
        assert field in [e["field"] for e in body["errors"]]
    return body


# --- maps: the owner decision ----------------------------------------------------------------


def test_maps_default_to_open_aerial_imagery(client):
    assert client.get(f"{ROOT}/maps").json() == {
        "provider": "osm",
        "style": "satellite",
        "bypass_external": False,
        "api_key": {"configured": False, "hint": None},  # never the key itself
    }
    assert client.get(ROOT).json()["categories"]["maps"]["provider"] == "osm"


def test_an_older_saved_file_without_a_style_gets_the_default_style(client, data_dir):
    (data_dir / "settings_maps_v2.json").write_text(json.dumps({"provider": "google"}))
    body = client.get(f"{ROOT}/maps").json()
    assert body["provider"] == "google" and body["style"] == "satellite"


def test_google_is_still_accepted_but_flagged_deprecated_in_the_schema(client):
    put = client.put(f"{ROOT}/maps", json={"provider": "google", "api_key": "dummy"})
    assert put.status_code == 200 and put.json()["provider"] == "google"
    fields = {f["key"]: f for f in client.get(f"{ROOT}/schema").json()["groups"]["maps"]["fields"]}
    choices = fields["provider"]["choices"]
    assert {"value": "osm"} in choices
    google = next(c for c in choices if c["value"] == "google")
    assert google == {
        "value": "google",
        "deprecated": True,
        "note": "Not used: the dashboard only loads open imagery.",
    }
    assert fields["style"]["choices"] == ["satellite", "standard", "terrain", "hybrid"]
    assert fields["provider"]["default"] == "osm" and fields["style"]["default"] == "satellite"


@pytest.mark.parametrize("style", ["satellite", "standard", "terrain", "hybrid"])
def test_every_known_style_is_accepted(client, style):
    assert client.put(f"{ROOT}/maps", json={"style": style}).json()["style"] == style


def test_maps_rejections_keep_the_existing_detail_text(client):
    body = _unprocessable(client.put(f"{ROOT}/maps", json={"provider": "bing"}), "provider")
    assert body["detail"] == "Unsupported map provider: bing"
    for payload, field in (
        ({"style": "neon"}, "style"),
        ({"style": 3}, "style"),
        ({"provider": None}, "provider"),
        ({"provider": ["osm"]}, "provider"),
        ({"bypass_external": "yes"}, "bypass_external"),
        ({"api_key": 12}, "api_key"),
    ):
        _unprocessable(client.put(f"{ROOT}/maps", json=payload), field)
    assert client.get(f"{ROOT}/maps").json()["style"] == "satellite"  # nothing was stored


def test_keys_the_backend_does_not_know_are_still_stored(client):
    sent = {"zoom_level": 18, "google_billing_warnings": True, "api_key": ""}
    assert client.put(f"{ROOT}/maps", json=sent).json()["zoom_level"] == 18
    assert (
        client.put(
            f"{ROOT}/security", json={"level": "password_totp", "totp_digits": 6}
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"{ROOT}/remote-access", json={"cloudflare": {"tunnel_name": "x"}, "auto_tls": 1}
        ).status_code
        == 200
    )
    assert (
        client.put(f"{ROOT}/system", json={"acme": {"enabled": True}, "sim_mode": True}).status_code
        == 200
    )


# --- the other groups ------------------------------------------------------------------------


def test_security_and_remote_access_rejections(client):
    body = _unprocessable(client.put(f"{ROOT}/security", json={"level": "none"}), "level")
    assert body["detail"] == "Unsupported security level: none"
    for payload in ({"level": 5}, {"level": None}, {"level": ["password_only"]}):
        _unprocessable(client.put(f"{ROOT}/security", json=payload), "level")
    body = _unprocessable(client.put(f"{ROOT}/remote-access", json={"provider": "x"}), "provider")
    assert body["detail"] == "Unsupported remote access provider: x"
    _unprocessable(client.put(f"{ROOT}/remote-access", json={"enabled": "yes"}), "enabled")
    assert client.get(f"{ROOT}/security").json() == {"level": "password_only"}


def test_system_rejections_name_the_dotted_field(client):
    bad = [
        ({"telemetry": {"cadence_hz": 0}}, "telemetry.cadence_hz"),
        ({"telemetry": {"cadence_hz": 11}}, "telemetry.cadence_hz"),
        ({"telemetry": {"cadence_hz": "5"}}, "telemetry.cadence_hz"),
        ({"telemetry": {"cadence_hz": True}}, "telemetry.cadence_hz"),
        ({"telemetry": {"cadence_hz": 2.5}}, "telemetry.cadence_hz"),
        ({"telemetry": {"latency_targets": {"pi5_ms": 400}}}, "telemetry.latency_targets.pi5_ms"),
        ({"telemetry": 3}, "telemetry"),
        ({"ui": {"unit_system": "furlongs"}}, "ui.unit_system"),
        ({"ui": "metric"}, "ui"),
        ({"simulation_mode": "on"}, "simulation_mode"),
        ({"network": {"backend_port": 70000}}, "network.backend_port"),
    ]
    for payload, field in bad:
        _unprocessable(client.put(f"{ROOT}/system", json=payload), field)
    ok = {"telemetry": {"cadence_hz": 3}, "ui": {"unit_system": "imperial", "theme": "x"}}
    body = client.put(f"{ROOT}/system", json=ok).json()
    assert body["telemetry"]["cadence_hz"] == 3 and body["telemetry"]["latency_targets"]
    assert client.get(f"{ROOT}/system").json()["ui"]["unit_system"] == "imperial"


def test_a_body_that_is_not_an_object_is_a_422_with_the_same_shape(client):
    for group in GROUP_URL.values():
        for raw in (b"[1]", b"null", b"not json", b""):
            _unprocessable(client.put(f"{ROOT}/{group}", content=raw))
    _unprocessable(client.put(f"{ROOT}/gps-policy", content=b"[1]"))


def test_every_schema_field_rejects_a_value_of_the_wrong_type(client):
    groups = client.get(f"{ROOT}/schema").json()["groups"]
    for group, url in {**GROUP_URL, "gps_policy": "gps-policy"}.items():
        for field in groups[group]["fields"]:
            wrong: object = {"not": "scalar"}
            payload: object = wrong
            for part in reversed(field["key"].split(".")):
                payload = {part: payload}
            resp = client.put(f"{ROOT}/{url}", json=payload)
            _unprocessable(resp, field["key"])


def test_a_failed_write_is_a_500_not_a_silent_200(client, data_dir, monkeypatch):
    def boom(filename, data):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(settings_router, "_save_store", boom)
    for group in GROUP_URL.values():
        resp = client.put(f"{ROOT}/{group}", json={})
        assert resp.status_code == 500 and "could not be saved" in resp.json()["detail"]


# --- GPS policy routes -----------------------------------------------------------------------


def test_gps_policy_defaults_and_shape(client):
    body = client.get(f"{ROOT}/gps-policy").json()
    assert (body["max_accuracy_m"], body["max_fix_age_s"], body["enabled"]) == (2.0, 10.0, True)
    assert body["limits"] == {
        "max_accuracy_m": {"min": 0.05, "max": 2.0, "default": 2.0, "unit": "m"},
        "max_fix_age_s": {"min": 1.0, "max": 120.0, "default": 10.0, "unit": "s"},
    }
    assert body["applies"] == "immediately" and body["monitor"] == {"check_interval_s": 1.0}
    assert body["updated_at"] is None
    assert "label" in body["effect"] and "pauses the mission" in body["effect"]
    assert "RTK" in body["effect"] and "above 2 m" in body["effect"]  # says what it cannot do


def test_gps_policy_round_trip(client, data_dir):
    put = client.put(f"{ROOT}/gps-policy", json={"max_accuracy_m": 1.5, "enabled": False})
    assert put.status_code == 200
    again = client.get(f"{ROOT}/gps-policy").json()
    assert (again["max_accuracy_m"], again["max_fix_age_s"], again["enabled"]) == (1.5, 10.0, False)
    assert again["updated_at"] and again == put.json()
    assert (data_dir / "gps_policy_v2.json").exists()


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"max_accuracy_m": 0.01}, "max_accuracy_m"),
        ({"max_accuracy_m": 60}, "max_accuracy_m"),
        ({"max_accuracy_m": 2.5}, "max_accuracy_m"),  # the 2 m cap for a mower with blades
        ({"max_fix_age_s": 0.5}, "max_fix_age_s"),
        ({"max_fix_age_s": 121}, "max_fix_age_s"),
        ({"max_fix_age_s": "10"}, "max_fix_age_s"),
        ({"enabled": "false"}, "enabled"),
        ({"enabled": 0}, "enabled"),
        ({"bogus": 1}, "bogus"),
    ],
)
def test_gps_policy_rejections_name_the_field(client, payload, field):
    _unprocessable(client.put(f"{ROOT}/gps-policy", json=payload), field)
    assert client.get(f"{ROOT}/gps-policy").json()["updated_at"] is None


def test_gps_policy_write_failure_is_a_500(client, monkeypatch):
    import os

    def boom(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", boom)
    resp = client.put(f"{ROOT}/gps-policy", json={"enabled": False})
    assert resp.status_code == 500 and "could not be saved" in resp.json()["detail"]


# --- schema ----------------------------------------------------------------------------------


def test_schema_lists_every_group_with_a_reason_for_each_verdict(client):
    body = client.get(f"{ROOT}/schema").json()
    assert set(body["groups"]) == {"system", "security", "remote_access", "maps", "gps_policy"}
    for name, group in body["groups"].items():
        assert group["endpoint"].startswith("/api/v2/settings/") and group["fields"], name
        for field in group["fields"]:
            assert {"key", "type", "applies", "applies_detail"} <= set(field), field
            assert field["applies"] in APPLIES and len(field["applies_detail"]) > 20
            if field["type"] == "enum":
                assert field["choices"], field


def test_schema_verdicts_for_known_readers(client):
    groups = client.get(f"{ROOT}/schema").json()["groups"]
    by_key = {g: {f["key"]: f for f in v["fields"]} for g, v in groups.items()}
    assert by_key["security"]["level"]["applies"] == "immediately"
    assert "auth.py" in by_key["security"]["level"]["applies_detail"]
    assert by_key["system"]["ui.unit_system"]["applies"] == "immediately"
    assert "preferences.ts" in by_key["system"]["ui.unit_system"]["applies_detail"]
    assert by_key["system"]["telemetry.cadence_hz"]["applies"] == "stored_only"
    assert by_key["remote_access"]["provider"]["applies"] == "stored_only"
    assert "config/remote_access.json" in by_key["remote_access"]["provider"]["applies_detail"]
    assert by_key["maps"]["style"]["applies"] == "immediately"
    assert {f["applies"] for f in groups["gps_policy"]["fields"]} == {"immediately"}
    assert by_key["gps_policy"]["max_fix_age_s"]["min"] == 1.0
    assert by_key["system"]["telemetry.cadence_hz"]["default"] == 5
    assert by_key["security"]["level"]["choices"] == sorted(settings_router._SECURITY_LEVELS)


def test_the_gps_schema_says_the_policy_is_the_mission_fix_gate(client):
    groups = client.get(f"{ROOT}/schema").json()["groups"]
    fields = {f["key"]: f["applies_detail"] for f in groups["gps_policy"]["fields"]}
    for detail in fields.values():
        # The gate's reader first, and what applies while the policy is off or never saved.
        assert "mission fix gate" in detail and "nav/fix_limits.py" in detail
        assert "position_max_accuracy_m, sensor_loss_grace_s" in detail
    # The age is the hold before the pause in the gate; only the monitor reads RobotState's age.
    assert "holds the levers at neutral before the mission pauses" in fields["max_fix_age_s"]
    assert "RobotState.last_updated" in fields["max_fix_age_s"]
