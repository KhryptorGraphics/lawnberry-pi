"""No settings route returns a stored secret; a write that omits or masks one keeps it."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import settings as settings_router
from backend.src.core.log_redaction import keep_secrets, mask_secrets

ROOT = "/api/v2/settings"
SECRET = "tok-3f9a1c77d2e84b06-ZYXW"
MASK = {"configured": True, "hint": "…ZYXW"}
# (route, store file, a body that saves a secret under a nested and a top-level key)
GROUPS = [
    ("remote-access", "settings_remote_access_v2.json"),
    ("maps", "settings_maps_v2.json"),
    ("security", "settings_security_v2.json"),
    ("system", "settings_profile_v2.json"),
]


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


def _body() -> dict:
    return {"tunnel_token": SECRET, "ngrok": {"authtoken": SECRET, "region": "us"}}


def _stored(data_dir, filename: str) -> dict:
    return json.loads((data_dir / filename).read_text())


@pytest.mark.parametrize(("route", "filename"), GROUPS)
def test_a_saved_secret_is_never_returned(client, data_dir, route, filename):
    put = client.put(f"{ROOT}/{route}", json=_body())
    assert put.status_code == 200, put.text
    for response in (put, client.get(f"{ROOT}/{route}")):
        assert SECRET not in response.text
        body = response.json()
        assert body["tunnel_token"] == MASK
        assert body["ngrok"] == {"authtoken": MASK, "region": "us"}
    assert _stored(data_dir, filename)["ngrok"]["authtoken"] == SECRET  # still kept


@pytest.mark.parametrize(("route", "filename"), GROUPS)
def test_sending_back_what_get_returned_keeps_the_secret(client, data_dir, route, filename):
    client.put(f"{ROOT}/{route}", json=_body())
    echoed = client.get(f"{ROOT}/{route}").json()
    echoed.pop("profile_version", None)
    assert client.put(f"{ROOT}/{route}", json=echoed).status_code == 200
    stored = _stored(data_dir, filename)
    assert stored["tunnel_token"] == SECRET and stored["ngrok"]["authtoken"] == SECRET


@pytest.mark.parametrize("blank", [None, "", "   ", "…ZYXW", "****", {"configured": True}])
def test_an_omitted_empty_or_masked_secret_keeps_the_stored_one(client, data_dir, blank):
    client.put(f"{ROOT}/remote-access", json=_body())
    # The parent object is resent without its secret, and the top-level one is blank.
    sent = {"tunnel_token": blank, "ngrok": {"region": "eu"}, "enabled": True}
    assert client.put(f"{ROOT}/remote-access", json=sent).status_code == 200
    stored = _stored(data_dir, "settings_remote_access_v2.json")
    assert stored["tunnel_token"] == SECRET
    assert stored["ngrok"] == {"authtoken": SECRET, "region": "eu"}
    assert stored["enabled"] is True


def test_a_new_value_replaces_the_secret_and_clear_removes_it(client, data_dir):
    client.put(f"{ROOT}/remote-access", json=_body())
    client.put(f"{ROOT}/remote-access", json={"tunnel_token": "another-secret-value-9999"})
    assert (
        _stored(data_dir, "settings_remote_access_v2.json")["tunnel_token"]
        == "another-secret-value-9999"
    )
    body = client.put(f"{ROOT}/remote-access", json={"tunnel_token": {"clear": True}}).json()
    assert body["tunnel_token"] == {"configured": False, "hint": None}
    assert _stored(data_dir, "settings_remote_access_v2.json")["tunnel_token"] is None


def test_maps_api_key_is_masked_and_kept(client, data_dir):
    put = client.put(f"{ROOT}/maps", json={"provider": "google", "api_key": SECRET})
    assert put.json()["api_key"] == MASK
    assert client.get(ROOT).json()["categories"]["maps"]["api_key"] == MASK
    assert SECRET not in client.get(ROOT).text
    # The dashboard saves the style without the key, or with the null it used to send.
    for sent in ({"style": "terrain"}, {"style": "hybrid", "api_key": None}):
        assert client.put(f"{ROOT}/maps", json=sent).json()["api_key"] == MASK
    assert _stored(data_dir, "settings_maps_v2.json")["api_key"] == SECRET
    assert client.get(f"{ROOT}/maps").json()["api_key"] == MASK
    # Nothing saved: not configured, and a short secret gets no hint.
    client.put(f"{ROOT}/maps", json={"api_key": {"clear": True}})
    assert client.get(f"{ROOT}/maps").json()["api_key"] == {"configured": False, "hint": None}
    client.put(f"{ROOT}/maps", json={"api_key": "dummy"})
    assert client.get(f"{ROOT}/maps").json()["api_key"] == {"configured": True, "hint": None}


def test_the_profile_routes_do_not_return_a_secret(client, data_dir):
    profile = {"profile_version": "9.0.0", "network": {"wifi_password": SECRET}}
    put = client.put(ROOT, json=profile)
    assert put.status_code == 200, put.text
    for response in (put, client.get(ROOT), client.get(f"{ROOT}/system")):
        assert SECRET not in response.text
        assert response.json()["network"]["wifi_password"] == MASK
    # A newer profile that resends the network block without the password keeps it.
    client.put(ROOT, json={"profile_version": "9.0.1", "network": {"hostname": "mower"}})
    stored = _stored(data_dir, "settings_profile_v2.json")
    assert stored["network"] == {"hostname": "mower", "wifi_password": SECRET}


def test_a_file_saved_before_masking_existed_is_masked_on_read(client, data_dir):
    (data_dir / "settings_remote_access_v2.json").write_text(
        json.dumps({"provider": "cloudflare", "cloudflare": {"api_token": SECRET}})
    )
    response = client.get(f"{ROOT}/remote-access")
    assert SECRET not in response.text
    assert response.json()["cloudflare"]["api_token"] == MASK


def test_the_schema_route_is_unchanged_by_masking(client):
    fields = client.get(f"{ROOT}/schema").json()["groups"]["maps"]["fields"]
    assert "api_key" in [f["key"] for f in fields]  # a "key" field is not a secret


def test_saving_a_secret_does_not_write_it_to_the_log_or_the_audit_trail(
    client, data_dir, caplog, monkeypatch
):
    from backend.src.core.persistence import PersistenceLayer

    layer = PersistenceLayer(str(data_dir / "audit.db"))
    monkeypatch.setattr("backend.src.core.persistence.persistence", layer)
    with caplog.at_level(logging.DEBUG):
        for route, _ in GROUPS:
            assert client.put(f"{ROOT}/{route}", json=_body()).status_code == 200
        client.put(f"{ROOT}/maps", json={"provider": SECRET})  # a rejected write
    assert SECRET not in caplog.text
    assert SECRET not in json.dumps(layer.load_audit_logs(limit=100))


def test_mask_and_keep_helpers():
    assert mask_secrets({"a": [{"password": "x"}], "key": "api_key"}) == {
        "a": [{"password": {"configured": True, "hint": None}}],
        "key": "api_key",
    }
    assert mask_secrets({"token": None})["token"] == {"configured": False, "hint": None}
    kept = keep_secrets({"n": {"secret": "s", "x": 1}}, {"n": {"x": 2}, "m": {"token": ""}})
    assert kept == {"n": {"x": 2, "secret": "s"}, "m": {"token": None}}
